// Copyright (C) 2019-2023 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.

#if defined(KNOWHERE_WITH_SVS) && defined(FAISS_SVS_HAS_GEM)

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "catch2/catch_test_macros.hpp"
#include "faiss/svs/IndexSVSGem.h"
#include "knowhere/bitsetview.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/dataset.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/utils.h"
#include "utils.h"

namespace {

// Trains a GemTrainingData codebook on the given tokens with the same defaults
// SvsGemIndexNode::Train uses, and saves it to a fresh temp file. Returns the path.
std::string
TrainAndSaveGemCodebook(int64_t dim, int64_t num_docs, const float* tokens, const size_t* offsets,
                        size_t num_centroids) {
    svs_runtime::GemTrainingParameters params{.num_centroids = num_centroids};
    svs_runtime::GemTrainingData* raw = nullptr;
    auto status = svs_runtime::GemTrainingData::build(&raw, static_cast<size_t>(dim), static_cast<size_t>(num_docs),
                                                      tokens, offsets, params);
    REQUIRE(status.ok());

    char tmpl[] = "/tmp/knowhere_gem_codebook_XXXXXX";
    int fd = mkstemp(tmpl);
    REQUIRE(fd >= 0);
    close(fd);
    std::string path(tmpl);

    std::ofstream out(path, std::ios::binary);
    auto save_status = raw->save(out);
    out.close();
    svs_runtime::GemTrainingData::destroy(raw);
    REQUIRE(save_status.ok());
    return path;
}

// Redirects stderr to a temp file for the lifetime of the object, so a test can inspect the
// runtime's "SVS_GEM_BUILD_PHASES" line, which goes straight to stderr via fprintf.
class StderrCapture {
 public:
    StderrCapture() {
        std::fflush(stderr);
        saved_fd_ = dup(fileno(stderr));
        char tmpl[] = "/tmp/knowhere_gem_stderr_XXXXXX";
        capture_fd_ = mkstemp(tmpl);
        path_ = tmpl;
        dup2(capture_fd_, fileno(stderr));
    }

    ~StderrCapture() {
        std::fflush(stderr);
        dup2(saved_fd_, fileno(stderr));
        close(saved_fd_);
        close(capture_fd_);
        std::remove(path_.c_str());
    }

    std::string
    Read() {
        std::fflush(stderr);
        std::ifstream in(path_);
        std::ostringstream ss;
        ss << in.rdbuf();
        return ss.str();
    }

 private:
    int saved_fd_;
    int capture_fd_;
    std::string path_;
};

// Builds a synthetic emb_list dataset of `num_docs` documents, each with a random token count in
// [min_len, max_len], dim `dim`. Reusing the same tensor and offsets as a query dataset makes every
// query doc identical to one indexed doc, so top-1 should name that doc for most queries.
knowhere::DataSetPtr
GenGemEmbListDataSet(int64_t num_docs, int64_t dim, int min_len, int max_len, uint64_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> len_distrib(min_len, max_len);
    std::uniform_real_distribution<float> val_distrib(-1.0f, 1.0f);

    auto offsets = std::make_unique<size_t[]>(num_docs + 1);
    offsets[0] = 0;
    for (int64_t i = 0; i < num_docs; ++i) {
        offsets[i + 1] = offsets[i] + static_cast<size_t>(len_distrib(rng));
    }
    const size_t total_tokens = offsets[num_docs];

    auto* tokens = new float[total_tokens * dim];
    for (size_t i = 0; i < total_tokens * static_cast<size_t>(dim); ++i) {
        tokens[i] = val_distrib(rng);
    }

    auto ds = knowhere::GenDataSet(static_cast<int64_t>(total_tokens), dim, tokens);
    ds->SetIsOwner(true);
    const size_t* offsets_const = offsets.release();
    ds->Set(knowhere::meta::EMB_LIST_OFFSET, offsets_const);
    ds->Set(knowhere::meta::EMB_LIST_COUNT, num_docs);
    return ds;
}

// Exact brute-force MaxSim (sum over query tokens of the best inner product against any
// token of the doc), for comparison with the flat tier's result. Returns (score, doc_id)
// pairs sorted descending, matching MAX_SIM_IP's bigger-is-closer convention.
std::vector<std::pair<float, int64_t>>
BruteForceMaxSim(int64_t dim, const float* db_tokens, const size_t* db_offsets, int64_t num_docs, const float* q_tokens,
                 size_t q_begin, size_t q_end) {
    std::vector<std::pair<float, int64_t>> scores;
    scores.reserve(num_docs);
    for (int64_t d = 0; d < num_docs; ++d) {
        float total = 0.0f;
        for (size_t qi = q_begin; qi < q_end; ++qi) {
            const float* qv = q_tokens + qi * static_cast<size_t>(dim);
            float best = -std::numeric_limits<float>::infinity();
            for (size_t di = db_offsets[d]; di < db_offsets[d + 1]; ++di) {
                const float* dv = db_tokens + di * static_cast<size_t>(dim);
                float ip = 0.0f;
                for (int64_t k = 0; k < dim; ++k) {
                    ip += qv[k] * dv[k];
                }
                best = std::max(best, ip);
            }
            total += best;
        }
        scores.emplace_back(total, d);
    }
    std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    return scores;
}

// A legacy ISGM blob plus the length of everything before the backend payload, so a test
// can splice bytes in right after the scalar fields without re-deriving that offset by hand.
struct LegacyIsgmBlob {
    std::string bytes;
    size_t header_len;  // bytes.substr(0, header_len) ends right after the "initialized" bool
};

// Builds a tiny real GEM graph index and serializes it using the pre-versioning ISGM
// record layout (no version/tier header, fourcc "ISGM"), byte for byte matching what
// index_write.cpp wrote before the flat tier was added. Verifies the reader still accepts
// that legacy record, loading it as the GEM tier.
LegacyIsgmBlob
BuildLegacyIsgmBlob(int64_t dim, int64_t num_docs, const float* tokens, const size_t* offsets, size_t num_centroids) {
    faiss::IndexSVSGem gem_idx(dim);
    gem_idx.num_centroids = num_centroids;
    gem_idx.num_threads = 1;
    gem_idx.build(static_cast<faiss::idx_t>(num_docs), tokens, offsets);

    std::ostringstream payload(std::ios::binary);
    gem_idx.serialize_impl(payload);

    std::ostringstream out(std::ios::binary);
    auto write = [&](const auto& v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    uint32_t fourcc = 'I' | ('S' << 8) | ('G' << 16) | ('M' << 24);
    write(fourcc);
    // read_index_header: d, ntotal, 2 unused idx_t, is_trained, metric_type (metric_arg
    // only follows for metric_type > 1; IndexSVSGem always uses METRIC_INNER_PRODUCT = 0).
    write(gem_idx.d);
    write(gem_idx.ntotal);
    faiss::idx_t dummy = 1 << 20;
    write(dummy);
    write(dummy);
    write(gem_idx.is_trained);
    write(gem_idx.metric_type);
    write(gem_idx.num_centroids);
    write(gem_idx.graph_max_degree);
    write(gem_idx.construction_window_size);
    write(gem_idx.alpha);
    write(gem_idx.prune_to);
    write(gem_idx.max_candidate_pool_size);
    write(gem_idx.transport_start);
    write(gem_idx.build_router);
    write(gem_idx.route_inserts);
    write(gem_idx.seed);
    write(gem_idx.num_threads);
    write(gem_idx.search_window_size);
    write(gem_idx.router_nprobe);
    write(gem_idx.is_trained);  // "initialized", which tracks is_trained exactly

    const size_t header_len = static_cast<size_t>(out.tellp());
    out << payload.str();
    return LegacyIsgmBlob{out.str(), header_len};
}

}  // namespace

TEST_CASE("Test SVS GEM Build and Search", "[svs][gem]") {
    const int64_t num_docs = 500;
    const int64_t dim = 32;
    const int32_t topk = 10;

    auto version = GenTestEmbListVersionList();

    auto train_ds = GenGemEmbListDataSet(num_docs, dim, /*min_len=*/4, /*max_len=*/12, /*seed=*/42);
    // Query with the indexed docs' own tokens: each query doc should name itself as top-1.
    auto query_ds = GenGemEmbListDataSet(num_docs, dim, /*min_len=*/4, /*max_len=*/12, /*seed=*/42);

    knowhere::Json conf;
    conf[knowhere::meta::DIM] = dim;
    conf[knowhere::meta::METRIC_TYPE] = knowhere::metric::MAX_SIM_IP;
    conf[knowhere::meta::TOPK] = topk;
    conf[knowhere::indexparam::RETRIEVAL_ANN_RATIO] = 10.0f;
    conf["emb_list_strategy"] = "gem";
    conf["gem_num_centroids"] = 64;

    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
    REQUIRE(idx.has_value());
    auto index = idx.value();

    REQUIRE(index.Type() == knowhere::IndexEnum::INDEX_SVS_GEM);
    REQUIRE(index.Build(train_ds, conf) == knowhere::Status::success);
    REQUIRE(index.Size() > 0);
    REQUIRE(index.Count() == num_docs);

    auto check_results = [&](const knowhere::DataSetPtr& result) {
        const auto* ids = result->GetIds();
        const auto* dists = result->GetDistance();
        int64_t self_match = 0;
        for (int64_t q = 0; q < num_docs; ++q) {
            float prev = std::numeric_limits<float>::max();
            for (int32_t j = 0; j < topk; ++j) {
                auto id = ids[q * topk + j];
                REQUIRE((id == -1 || (id >= 0 && id < num_docs)));
                if (id != -1) {
                    REQUIRE(dists[q * topk + j] <= prev);
                    prev = dists[q * topk + j];
                }
            }
            if (ids[q * topk] == q) {
                self_match++;
            }
        }
        // ANN retrieval is approximate; require a strong majority of queries to self-match.
        REQUIRE(self_match >= num_docs * 9 / 10);
    };

    SECTION("Build and search") {
        auto res = index.Search(query_ds, conf, nullptr);
        REQUIRE(res.has_value());
        check_results(res.value());
    }

    SECTION("Build without the Knowhere build pool") {
        auto idx2 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx2.has_value());
        auto index2 = idx2.value();
        REQUIRE(index2.Build(train_ds, conf, /*use_knowhere_build_pool=*/false) == knowhere::Status::success);

        auto res = index2.Search(query_ds, conf, nullptr);
        REQUIRE(res.has_value());
        check_results(res.value());
    }

    SECTION("Serialize/Deserialize round trip") {
        auto res1 = index.Search(query_ds, conf, nullptr);
        REQUIRE(res1.has_value());

        knowhere::BinarySet bs;
        REQUIRE(index.Serialize(bs) == knowhere::Status::success);

        auto idx2 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx2.has_value());
        auto index2 = idx2.value();
        REQUIRE(index2.Deserialize(bs, conf) == knowhere::Status::success);

        auto res2 = index2.Search(query_ds, conf, nullptr);
        REQUIRE(res2.has_value());

        const auto rows = res1.value()->GetRows();
        const auto* ids1 = res1.value()->GetIds();
        const auto* ids2 = res2.value()->GetIds();
        const auto* dists1 = res1.value()->GetDistance();
        const auto* dists2 = res2.value()->GetDistance();
        for (int64_t i = 0; i < rows * topk; ++i) {
            REQUIRE(ids1[i] == ids2[i]);
            REQUIRE(dists1[i] == dists2[i]);
        }
    }

    SECTION("File-based serialize/deserialize round trip") {
        auto res1 = index.Search(query_ds, conf, nullptr);
        REQUIRE(res1.has_value());

        knowhere::BinarySet bs;
        REQUIRE(index.Serialize(bs) == knowhere::Status::success);
        auto binary = bs.GetByName(index.Type());
        REQUIRE(binary != nullptr);
        // DeserializeFromFile's emb_list wrapper reads the doc-boundary metadata and the
        // raw token store (GEM needs both for stage-2 rerank) from their own files,
        // separate from the index blob; Deserialize(BinarySet) needs none of this.
        auto meta_binary = bs.GetByName(knowhere::meta::EMB_LIST_META);
        REQUIRE(meta_binary != nullptr);
        auto raw_binary = bs.GetByName(knowhere::meta::EMB_LIST_RAW_INDEX);
        REQUIRE(raw_binary != nullptr);

        const auto path = std::filesystem::temp_directory_path() / "knowhere_gem_tier_file_roundtrip.index";
        const auto meta_path = std::filesystem::temp_directory_path() / "knowhere_gem_tier_file_roundtrip.meta";
        const auto raw_path = std::filesystem::temp_directory_path() / "knowhere_gem_tier_file_roundtrip.raw";
        std::filesystem::remove(path);
        std::filesystem::remove(meta_path);
        std::filesystem::remove(raw_path);
        {
            std::ofstream out(path, std::ios::binary);
            REQUIRE(out.is_open());
            out.write(reinterpret_cast<const char*>(binary->data.get()), binary->size);
            std::ofstream meta_out(meta_path, std::ios::binary);
            REQUIRE(meta_out.is_open());
            meta_out.write(reinterpret_cast<const char*>(meta_binary->data.get()), meta_binary->size);
            std::ofstream raw_out(raw_path, std::ios::binary);
            REQUIRE(raw_out.is_open());
            raw_out.write(reinterpret_cast<const char*>(raw_binary->data.get()), raw_binary->size);
        }

        auto idx2 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx2.has_value());
        auto index2 = idx2.value();
        auto load_conf = conf;
        load_conf["emb_list_meta_file_path"] = meta_path.string();
        load_conf["emb_list_raw_index_file_path"] = raw_path.string();
        REQUIRE(index2.DeserializeFromFile(path.string(), load_conf) == knowhere::Status::success);
        std::filesystem::remove(path);
        std::filesystem::remove(meta_path);
        std::filesystem::remove(raw_path);

        auto res2 = index2.Search(query_ds, conf, nullptr);
        REQUIRE(res2.has_value());

        const auto rows = res1.value()->GetRows();
        const auto* ids1 = res1.value()->GetIds();
        const auto* ids2 = res2.value()->GetIds();
        const auto* dists1 = res1.value()->GetDistance();
        const auto* dists2 = res2.value()->GetDistance();
        for (int64_t i = 0; i < rows * topk; ++i) {
            REQUIRE(ids1[i] == ids2[i]);
            REQUIRE(dists1[i] == dists2[i]);
        }
    }

    SECTION("Bitset filtering excludes docs") {
        // Bit i set means doc i is excluded: filter out every even-numbered doc.
        std::vector<uint8_t> bitset_data((num_docs + 7) / 8, 0);
        for (int64_t i = 0; i < num_docs; i += 2) {
            bitset_data[i / 8] |= static_cast<uint8_t>(1u << (i % 8));
        }
        knowhere::BitsetView bitset(bitset_data.data(), num_docs);

        auto res = index.Search(query_ds, conf, bitset);
        REQUIRE(res.has_value());
        const auto* ids = res.value()->GetIds();
        for (int64_t q = 0; q < num_docs; ++q) {
            for (int32_t j = 0; j < topk; ++j) {
                auto id = ids[q * topk + j];
                // No filtered (even) doc id may appear in the results.
                REQUIRE((id == -1 || id % 2 != 0));
            }
        }
    }

    SECTION("Pretrained codebook build skips training") {
        auto codebook_path = TrainAndSaveGemCodebook(dim, num_docs, (const float*)train_ds->GetTensor(),
                                                     train_ds->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET), 64);

        knowhere::Json pretrained_conf = conf;
        pretrained_conf["gem_codebook_path"] = codebook_path;

        auto idx3 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx3.has_value());
        auto index3 = idx3.value();

        StderrCapture capture;
        REQUIRE(index3.Build(train_ds, pretrained_conf) == knowhere::Status::success);
        auto log = capture.Read();
        std::remove(codebook_path.c_str());
        // A pretrained codebook skips k-means: finish_build's train_s stays at its zero default.
        REQUIRE(log.find("train_s=0.000") != std::string::npos);

        auto res = index3.Search(query_ds, pretrained_conf, nullptr);
        REQUIRE(res.has_value());
        check_results(res.value());
    }

    SECTION("Pretrained codebook matches internal training on the same data and seed") {
        auto codebook_path = TrainAndSaveGemCodebook(dim, num_docs, (const float*)train_ds->GetTensor(),
                                                     train_ds->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET), 64);

        knowhere::Json pretrained_conf = conf;
        pretrained_conf["gem_codebook_path"] = codebook_path;

        auto idx3 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx3.has_value());
        auto index3 = idx3.value();
        REQUIRE(index3.Build(train_ds, pretrained_conf) == knowhere::Status::success);
        std::remove(codebook_path.c_str());

        auto res1 = index.Search(query_ds, conf, nullptr);
        auto res2 = index3.Search(query_ds, pretrained_conf, nullptr);
        REQUIRE(res1.has_value());
        REQUIRE(res2.has_value());

        const auto rows = res1.value()->GetRows();
        const auto* ids1 = res1.value()->GetIds();
        const auto* ids2 = res2.value()->GetIds();
        const auto* dists1 = res1.value()->GetDistance();
        const auto* dists2 = res2.value()->GetDistance();
        for (int64_t i = 0; i < rows * topk; ++i) {
            REQUIRE(ids1[i] == ids2[i]);
            REQUIRE(dists1[i] == dists2[i]);
        }
    }

    SECTION("Serialize/Deserialize round trip with a pretrained codebook") {
        auto codebook_path = TrainAndSaveGemCodebook(dim, num_docs, (const float*)train_ds->GetTensor(),
                                                     train_ds->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET), 64);

        knowhere::Json pretrained_conf = conf;
        pretrained_conf["gem_codebook_path"] = codebook_path;

        auto idx3 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx3.has_value());
        auto index3 = idx3.value();
        REQUIRE(index3.Build(train_ds, pretrained_conf) == knowhere::Status::success);
        std::remove(codebook_path.c_str());

        auto res1 = index3.Search(query_ds, pretrained_conf, nullptr);
        REQUIRE(res1.has_value());

        knowhere::BinarySet bs;
        REQUIRE(index3.Serialize(bs) == knowhere::Status::success);

        auto idx4 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx4.has_value());
        auto index4 = idx4.value();
        REQUIRE(index4.Deserialize(bs, pretrained_conf) == knowhere::Status::success);

        auto res2 = index4.Search(query_ds, pretrained_conf, nullptr);
        REQUIRE(res2.has_value());

        const auto rows = res1.value()->GetRows();
        const auto* ids1 = res1.value()->GetIds();
        const auto* ids2 = res2.value()->GetIds();
        const auto* dists1 = res1.value()->GetDistance();
        const auto* dists2 = res2.value()->GetDistance();
        for (int64_t i = 0; i < rows * topk; ++i) {
            REQUIRE(ids1[i] == ids2[i]);
            REQUIRE(dists1[i] == dists2[i]);
        }
    }

    SECTION("Bad codebook path gives a clear error") {
        knowhere::Json bad_conf = conf;
        bad_conf["gem_codebook_path"] = "/nonexistent/path/to/gem_codebook_that_does_not_exist.bin";

        auto idx3 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx3.has_value());
        auto index3 = idx3.value();
        REQUIRE(index3.Build(train_ds, bad_conf) == knowhere::Status::invalid_args);
    }
}

TEST_CASE("Test SVS GEM flat tier", "[svs][gem]") {
    const int64_t num_docs = 20;
    const int64_t dim = 16;
    const int32_t topk = 5;

    auto version = GenTestEmbListVersionList();
    auto train_ds = GenGemEmbListDataSet(num_docs, dim, /*min_len=*/4, /*max_len=*/8, /*seed=*/7);
    auto query_ds = GenGemEmbListDataSet(num_docs, dim, /*min_len=*/4, /*max_len=*/8, /*seed=*/7);

    knowhere::Json conf;
    conf[knowhere::meta::DIM] = dim;
    conf[knowhere::meta::METRIC_TYPE] = knowhere::metric::MAX_SIM_IP;
    conf[knowhere::meta::TOPK] = topk;
    conf[knowhere::indexparam::RETRIEVAL_ANN_RATIO] = 10.0f;
    conf["emb_list_strategy"] = "gem";
    conf["gem_num_centroids"] = 8;
    // num_docs (20) is below this, so the segment gets the flat tier.
    conf["gem_flat_tier_max_docs"] = 100;

    auto idx = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
    REQUIRE(idx.has_value());
    auto index = idx.value();
    REQUIRE(index.Build(train_ds, conf) == knowhere::Status::success);
    REQUIRE(index.Count() == num_docs);

    const auto* db_tokens = static_cast<const float*>(train_ds->GetTensor());
    const auto* db_offsets = train_ds->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
    const auto* q_tokens = static_cast<const float*>(query_ds->GetTensor());
    const auto* q_offsets = query_ds->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);

    auto check_exact = [&](const knowhere::DataSetPtr& result) {
        const auto* ids = result->GetIds();
        const auto* dists = result->GetDistance();
        for (int64_t q = 0; q < num_docs; ++q) {
            auto brute =
                BruteForceMaxSim(dim, db_tokens, db_offsets, num_docs, q_tokens, q_offsets[q], q_offsets[q + 1]);
            for (int32_t j = 0; j < topk; ++j) {
                auto id = ids[q * topk + j];
                REQUIRE(id == brute[j].second);
                REQUIRE(std::abs(dists[q * topk + j] - brute[j].first) < 1e-3f);
            }
        }
    };

    SECTION("Exact MaxSim top-k against a brute-force reference") {
        auto res = index.Search(query_ds, conf, nullptr);
        REQUIRE(res.has_value());
        check_exact(res.value());
    }

    SECTION("GEM-only search params are ignored") {
        auto conf_with_gem_params = conf;
        conf_with_gem_params["svs_search_window_size"] = 1;
        conf_with_gem_params["gem_router_nprobe"] = 1;
        auto res = index.Search(query_ds, conf_with_gem_params, nullptr);
        REQUIRE(res.has_value());
        check_exact(res.value());
    }

    SECTION("Binset serialize/deserialize round trip") {
        knowhere::BinarySet bs;
        REQUIRE(index.Serialize(bs) == knowhere::Status::success);

        auto idx2 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx2.has_value());
        auto index2 = idx2.value();
        REQUIRE(index2.Deserialize(bs, conf) == knowhere::Status::success);
        REQUIRE(index2.Count() == num_docs);

        auto res = index2.Search(query_ds, conf, nullptr);
        REQUIRE(res.has_value());
        check_exact(res.value());
    }

    SECTION("File-based serialize/deserialize round trip") {
        knowhere::BinarySet bs;
        REQUIRE(index.Serialize(bs) == knowhere::Status::success);
        auto binary = bs.GetByName(index.Type());
        REQUIRE(binary != nullptr);
        auto meta_binary = bs.GetByName(knowhere::meta::EMB_LIST_META);
        REQUIRE(meta_binary != nullptr);
        auto raw_binary = bs.GetByName(knowhere::meta::EMB_LIST_RAW_INDEX);
        REQUIRE(raw_binary != nullptr);

        const auto path = std::filesystem::temp_directory_path() / "knowhere_gem_flat_tier_file_roundtrip.index";
        const auto meta_path = std::filesystem::temp_directory_path() / "knowhere_gem_flat_tier_file_roundtrip.meta";
        const auto raw_path = std::filesystem::temp_directory_path() / "knowhere_gem_flat_tier_file_roundtrip.raw";
        std::filesystem::remove(path);
        std::filesystem::remove(meta_path);
        std::filesystem::remove(raw_path);
        {
            std::ofstream out(path, std::ios::binary);
            REQUIRE(out.is_open());
            out.write(reinterpret_cast<const char*>(binary->data.get()), binary->size);
            std::ofstream meta_out(meta_path, std::ios::binary);
            REQUIRE(meta_out.is_open());
            meta_out.write(reinterpret_cast<const char*>(meta_binary->data.get()), meta_binary->size);
            std::ofstream raw_out(raw_path, std::ios::binary);
            REQUIRE(raw_out.is_open());
            raw_out.write(reinterpret_cast<const char*>(raw_binary->data.get()), raw_binary->size);
        }

        auto idx2 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx2.has_value());
        auto index2 = idx2.value();
        auto load_conf = conf;
        load_conf["emb_list_meta_file_path"] = meta_path.string();
        load_conf["emb_list_raw_index_file_path"] = raw_path.string();
        REQUIRE(index2.DeserializeFromFile(path.string(), load_conf) == knowhere::Status::success);
        REQUIRE(index2.Count() == num_docs);

        auto res = index2.Search(query_ds, conf, nullptr);
        REQUIRE(res.has_value());
        check_exact(res.value());
        std::filesystem::remove(path);
        std::filesystem::remove(meta_path);
        std::filesystem::remove(raw_path);
    }
}

TEST_CASE("Test SVS GEM record versioning", "[svs][gem]") {
    const int64_t num_docs = 30;
    const int64_t dim = 16;
    const int32_t topk = 5;

    auto version = GenTestEmbListVersionList();
    auto train_ds = GenGemEmbListDataSet(num_docs, dim, /*min_len=*/4, /*max_len=*/8, /*seed=*/11);
    auto query_ds = GenGemEmbListDataSet(num_docs, dim, /*min_len=*/4, /*max_len=*/8, /*seed=*/11);

    knowhere::Json conf;
    conf[knowhere::meta::DIM] = dim;
    conf[knowhere::meta::METRIC_TYPE] = knowhere::metric::MAX_SIM_IP;
    conf[knowhere::meta::TOPK] = topk;
    conf[knowhere::indexparam::RETRIEVAL_ANN_RATIO] = 10.0f;
    conf["emb_list_strategy"] = "gem";
    conf["gem_num_centroids"] = 8;

    SECTION("A GEM segment at or above the threshold stays on the GEM tier") {
        auto gem_conf = conf;
        gem_conf["gem_flat_tier_max_docs"] = num_docs;  // threshold == num_docs: not below it

        auto idx =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx.has_value());
        auto index = idx.value();
        REQUIRE(index.Build(train_ds, gem_conf) == knowhere::Status::success);

        auto res = index.Search(query_ds, gem_conf, nullptr);
        REQUIRE(res.has_value());
        const auto* ids = res.value()->GetIds();
        int64_t self_match = 0;
        for (int64_t q = 0; q < num_docs; ++q) {
            if (ids[q * topk] == q) {
                self_match++;
            }
        }
        REQUIRE(self_match >= num_docs * 9 / 10);
    }

    SECTION("A legacy ISGM blob (no version/tier header) loads as the GEM tier") {
        // Build a real index first to get a binset with a valid EMB_LIST_META entry (the
        // emb_list wrapper around Deserialize requires one), then swap in a hand-rolled
        // pre-versioning ISGM payload for just the SVS_GEM blob.
        auto idx0 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx0.has_value());
        auto index0 = idx0.value();
        REQUIRE(index0.Build(train_ds, conf) == knowhere::Status::success);
        knowhere::BinarySet bs;
        REQUIRE(index0.Serialize(bs) == knowhere::Status::success);

        const auto* tokens = static_cast<const float*>(train_ds->GetTensor());
        const auto* offsets = train_ds->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
        auto legacy = BuildLegacyIsgmBlob(dim, num_docs, tokens, offsets, /*num_centroids=*/8);
        std::shared_ptr<uint8_t[]> data(new uint8_t[legacy.bytes.size()]);
        std::memcpy(data.get(), legacy.bytes.data(), legacy.bytes.size());
        bs.Append(knowhere::IndexEnum::INDEX_SVS_GEM, data, legacy.bytes.size());

        auto idx =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx.has_value());
        auto index = idx.value();
        REQUIRE(index.Deserialize(bs, conf) == knowhere::Status::success);
        REQUIRE(index.Count() == num_docs);

        auto res = index.Search(query_ds, conf, nullptr);
        REQUIRE(res.has_value());
    }

    SECTION("An unknown ISGV record version fails with a clear error") {
        const auto* tokens = static_cast<const float*>(train_ds->GetTensor());
        const auto* offsets = train_ds->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
        auto legacy = BuildLegacyIsgmBlob(dim, num_docs, tokens, offsets, /*num_centroids=*/8);

        // Rewrite the legacy blob's fourcc from ISGM to ISGV and splice in a bogus version
        // (99) + a valid tier byte (1, GEM) right after the scalar GEM build-param fields,
        // where the ISGV header puts them (see index_read.cpp's ISGM/ISGV branch).
        REQUIRE(legacy.bytes.size() > 4);
        legacy.bytes[0] = 'I';
        legacy.bytes[1] = 'S';
        legacy.bytes[2] = 'G';
        legacy.bytes[3] = 'V';

        uint32_t bad_version = 99;
        uint8_t gem_tier = 1;
        // header_len includes the "initialized" bool, which must stay last: splice the
        // new version+tier bytes in just before it.
        const size_t fields_end = legacy.header_len - sizeof(bool);
        std::string with_version = legacy.bytes.substr(0, fields_end);
        with_version.append(reinterpret_cast<const char*>(&bad_version), sizeof(bad_version));
        with_version.append(reinterpret_cast<const char*>(&gem_tier), sizeof(gem_tier));
        with_version.append(legacy.bytes.substr(fields_end));

        knowhere::BinarySet bs;
        std::shared_ptr<uint8_t[]> data(new uint8_t[with_version.size()]);
        std::memcpy(data.get(), with_version.data(), with_version.size());
        bs.Append(knowhere::IndexEnum::INDEX_SVS_GEM, data, with_version.size());

        auto idx =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx.has_value());
        auto index = idx.value();
        REQUIRE(index.Deserialize(bs, conf) == knowhere::Status::faiss_inner_error);
    }
}

TEST_CASE("Test SVS GEM native rerank", "[svs][gem]") {
    const int64_t num_docs = 200;
    const int64_t dim = 16;
    const int32_t topk = 5;

    auto version = GenTestEmbListVersionList();
    auto train_ds = GenGemEmbListDataSet(num_docs, dim, /*min_len=*/4, /*max_len=*/8, /*seed=*/123);
    auto query_ds = GenGemEmbListDataSet(num_docs, dim, /*min_len=*/4, /*max_len=*/8, /*seed=*/123);

    knowhere::Json conf;
    conf[knowhere::meta::DIM] = dim;
    conf[knowhere::meta::METRIC_TYPE] = knowhere::metric::MAX_SIM_IP;
    conf[knowhere::meta::TOPK] = topk;
    conf[knowhere::indexparam::RETRIEVAL_ANN_RATIO] = 10.0f;
    conf["emb_list_strategy"] = "gem";
    conf["gem_num_centroids"] = 32;

    const auto* db_tokens = static_cast<const float*>(train_ds->GetTensor());
    const auto* db_offsets = train_ds->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);
    const auto* q_tokens = static_cast<const float*>(query_ds->GetTensor());
    const auto* q_offsets = query_ds->Get<const size_t*>(knowhere::meta::EMB_LIST_OFFSET);

    // Checks every returned (id, dist) against the exact brute-force MaxSim for that specific doc:
    // valid regardless of which candidates ANN admitted into the rerank window. bf16 has ~0.4%
    // relative error; this epsilon is generous for the score magnitudes this dataset produces.
    // Both bf16 operands round to 8 mantissa bits; observed error on this data is 0.24-0.31% of the score.
    constexpr float kBf16RelTol = 0.01f;
    auto check_scores_match_exact_maxsim = [&](const knowhere::DataSetPtr& result, float rel_tol) {
        const auto* ids = result->GetIds();
        const auto* dists = result->GetDistance();
        for (int64_t q = 0; q < num_docs; ++q) {
            auto exact =
                BruteForceMaxSim(dim, db_tokens, db_offsets, num_docs, q_tokens, q_offsets[q], q_offsets[q + 1]);
            for (int32_t j = 0; j < topk; ++j) {
                auto id = ids[q * topk + j];
                if (id < 0) {
                    continue;
                }
                auto it = std::find_if(exact.begin(), exact.end(), [&](const auto& p) { return p.second == id; });
                REQUIRE(it != exact.end());
                REQUIRE(std::abs(dists[q * topk + j] - it->first) <= rel_tol * std::abs(it->first) + 1e-4f);
            }
        }
    };

    knowhere::Json native_conf = conf;
    native_conf["gem_native_rerank"] = true;
    auto idx_native =
        knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
    REQUIRE(idx_native.has_value());
    auto index_native = idx_native.value();
    REQUIRE(index_native.Build(train_ds, native_conf) == knowhere::Status::success);

    knowhere::Json fallback_conf = conf;
    fallback_conf["gem_native_rerank"] = false;
    auto idx_fallback =
        knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
    REQUIRE(idx_fallback.has_value());
    auto index_fallback = idx_fallback.value();
    REQUIRE(index_fallback.Build(train_ds, fallback_conf) == knowhere::Status::success);

    SECTION("Native rerank scores match exact MaxSim") {
        auto res = index_native.Search(query_ds, native_conf, nullptr);
        REQUIRE(res.has_value());
        check_scores_match_exact_maxsim(res.value(), kBf16RelTol);
    }

    SECTION("An index built without kept tokens falls back to Knowhere's own rerank, exactly") {
        // fp32 CalcDistByStorageIds rerank has no bf16 error, so this tolerance is tight.
        auto res = index_fallback.Search(query_ds, fallback_conf, nullptr);
        REQUIRE(res.has_value());
        check_scores_match_exact_maxsim(res.value(), /*rel_tol=*/1e-5f);
    }

    SECTION("Native rerank is at least as good as the Knowhere fallback, rank by rank") {
        auto res_native = index_native.Search(query_ds, native_conf, nullptr);
        auto res_fallback = index_fallback.Search(query_ds, fallback_conf, nullptr);
        REQUIRE(res_native.has_value());
        REQUIRE(res_fallback.has_value());

        const auto* ids_native = res_native.value()->GetIds();
        const auto* ids_fallback = res_fallback.value()->GetIds();
        const auto* dists_native = res_native.value()->GetDistance();
        const auto* dists_fallback = res_fallback.value()->GetDistance();
        for (int64_t q = 0; q < num_docs; ++q) {
            auto exact =
                BruteForceMaxSim(dim, db_tokens, db_offsets, num_docs, q_tokens, q_offsets[q], q_offsets[q + 1]);
            auto exact_of = [&](int64_t id) {
                auto it = std::find_if(exact.begin(), exact.end(), [&](const auto& p) { return p.second == id; });
                REQUIRE(it != exact.end());
                return it->first;
            };
            for (int32_t j = 0; j < topk; ++j) {
                auto idn = ids_native[q * topk + j];
                auto idf = ids_fallback[q * topk + j];
                if (idn < 0 || idf < 0) {
                    continue;
                }
                float native_exact = exact_of(idn);
                float fallback_exact = exact_of(idf);
                // Native reranks SVS's whole window, the fallback only the ann_k it is handed: native may only win.
                REQUIRE(native_exact >= fallback_exact - kBf16RelTol * std::abs(fallback_exact));
                REQUIRE(std::abs(dists_fallback[q * topk + j] - fallback_exact) <=
                        1e-5f * std::abs(fallback_exact) + 1e-4f);
                if (j > 0 && ids_native[q * topk + j - 1] >= 0) {
                    float prev = exact_of(ids_native[q * topk + j - 1]);
                    REQUIRE(prev >= native_exact - kBf16RelTol * std::abs(native_exact));
                }
            }
        }
    }

    SECTION("emb_list_rerank=false returns the ANN candidates without reranking") {
        auto reranked = index_native.Search(query_ds, native_conf, nullptr);
        REQUIRE(reranked.has_value());

        knowhere::Json unranked_conf = native_conf;
        unranked_conf["emb_list_rerank"] = false;
        auto unranked = index_native.Search(query_ds, unranked_conf, nullptr);
        REQUIRE(unranked.has_value());

        const auto* ids_u = unranked.value()->GetIds();
        for (int64_t q = 0; q < num_docs; ++q) {
            for (int32_t j = 0; j < topk; ++j) {
                auto id = ids_u[q * topk + j];
                REQUIRE((id == -1 || (id >= 0 && id < num_docs)));
            }
        }
        // Toggling the flag must change what's returned: a qCH-ordered, unreranked window is not
        // the same as the exact MaxSim ranking the other SECTIONs verify above.
        const auto* ids_r = reranked.value()->GetIds();
        const auto* dists_r = reranked.value()->GetDistance();
        const auto* dists_u = unranked.value()->GetDistance();
        bool any_different = false;
        for (int64_t i = 0; i < num_docs * topk; ++i) {
            if (ids_r[i] != ids_u[i] || std::abs(dists_r[i] - dists_u[i]) > 1e-6f) {
                any_different = true;
                break;
            }
        }
        REQUIRE(any_different);
    }

    SECTION("Serialize/Deserialize keeps native rerank working") {
        knowhere::BinarySet bs;
        REQUIRE(index_native.Serialize(bs) == knowhere::Status::success);

        auto idx2 =
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_SVS_GEM, version);
        REQUIRE(idx2.has_value());
        auto index2 = idx2.value();
        REQUIRE(index2.Deserialize(bs, native_conf) == knowhere::Status::success);

        auto res = index2.Search(query_ds, native_conf, nullptr);
        REQUIRE(res.has_value());
        // Must still be true native rerank post-reload, not a lucky match with the qCH order:
        // the faiss-level keep_tokens_for_rerank member is build-time-only and defaults to false
        // after a fresh load, so this also exercises search_sets' per-call capability discovery.
        check_scores_match_exact_maxsim(res.value(), kBf16RelTol);
    }
}

#endif  // defined(KNOWHERE_WITH_SVS) && defined(FAISS_SVS_HAS_GEM)
