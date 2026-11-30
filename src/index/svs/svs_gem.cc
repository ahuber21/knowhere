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

#include <chrono>
#include <fstream>
#include <limits>
#include <optional>
#include <type_traits>

#include "common/metric.h"
#include "faiss/cppcontrib/knowhere/impl/CountSizeIOWriter.h"
#include "faiss/index_io.h"
#include "faiss/svs/IndexSVSGem.h"
#include "folly/ScopeGuard.h"
#include "index/svs/svs_config.h"
#include "io/memory_io.h"
#include "knowhere/bitsetview_idselector.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/task.h"
#include "knowhere/context.h"
#include "knowhere/emb_list_utils.h"
#include "knowhere/feature.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/log.h"
#include "knowhere/utils.h"

namespace knowhere {

namespace {
// 0: NorthWest, 1: CheapestRow, matching faiss::IndexSVSGem::transport_start.
std::optional<int>
str_to_gem_transport_start(const std::string& s) {
    if (s == "northwest") {
        return 0;
    }
    if (s == "cheapestrow") {
        return 1;
    }
    return std::nullopt;
}

// Concurrent segment builds share the build pool instead of each starting its own threads. Calling
// parallel_for from a build-pool thread (Index::BuildAsync) can deadlock once the pool is saturated.
class KnowhereGemBuildThreadPool : public svs_runtime::ThreadPoolInterface {
 public:
    explicit KnowhereGemBuildThreadPool(std::shared_ptr<ThreadPool> pool) : pool_(std::move(pool)) {
    }

    size_t
    size() const override {
        return pool_->size();
    }

    void
    parallel_for(size_t n, const std::function<void(size_t)>& fn) override {
        std::vector<folly::Future<folly::Unit>> futures;
        futures.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            futures.emplace_back(pool_->push([&fn, i]() { fn(i); }));
        }
        // collectAll (inside WaitAllSuccess) joins every future before the loop that rethrows,
        // so a failing task never leaves a sibling task's thread unjoined.
        WaitAllSuccess(futures);
    }

 private:
    std::shared_ptr<ThreadPool> pool_;
};
}  // namespace

// SVS_GEM indexes multi-vector documents (sets of tokens) directly: the base index holds the sets
// itself, so it only ever sees the "gem" emb_list strategy and fp32 data.
template <typename DataType>
class SvsGemIndexNode : public IndexNode {
    // The emb_list raw token store that stage 2 reads is fp32-only.
    static_assert(std::is_same_v<DataType, fp32>, "SVS_GEM supports fp32 tokens only");

 public:
    SvsGemIndexNode(const int32_t version, const Object& object) : IndexNode(version), index_(nullptr) {
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        const SvsGemConfig& g_cfg = static_cast<const SvsGemConfig&>(*cfg);

        if (g_cfg.emb_list_strategy.value_or("") != meta::EMB_LIST_STRATEGY_GEM) {
            LOG_KNOWHERE_ERROR_ << "SVS_GEM requires emb_list_strategy=gem";
            return Status::invalid_args;
        }

        const size_t* lims = dataset->Get<const size_t*>(meta::EMB_LIST_OFFSET);
        if (lims == nullptr) {
            LOG_KNOWHERE_ERROR_ << "SVS_GEM requires emb_list data (missing EMB_LIST_OFFSET)";
            return Status::invalid_args;
        }
        size_t num_docs = 0;
        try {
            num_docs = GetEmbListCount(dataset);
        } catch (const std::exception& e) {
            LOG_KNOWHERE_ERROR_ << "SVS_GEM: " << e.what();
            return Status::invalid_args;
        }

        // Below the threshold the segment gets the exact flat tier and never trains or
        // loads a codebook; Add() reads use_flat_tier_ to build the same way.
        const auto flat_threshold = static_cast<size_t>(g_cfg.gem_flat_tier_max_docs.value());
        use_flat_tier_ = flat_threshold > 0 && num_docs < flat_threshold;
        if (use_flat_tier_) {
            LOG_KNOWHERE_INFO_ << "SVS_GEM train: tier=flat num_docs=" << num_docs << " train_s=0.000";
            return Status::success;
        }

        const auto train_start = std::chrono::steady_clock::now();
        const auto codebook_path = g_cfg.gem_codebook_path.value_or("");
        if (!codebook_path.empty()) {
            std::ifstream in(codebook_path, std::ios::binary);
            if (!in) {
                LOG_KNOWHERE_ERROR_ << "SVS_GEM: failed to open gem_codebook_path '" << codebook_path << "'";
                return Status::invalid_args;
            }
            svs_runtime::GemTrainingData* raw = nullptr;
            auto status = svs_runtime::GemTrainingData::load(&raw, in);
            if (!status.ok()) {
                LOG_KNOWHERE_ERROR_ << "SVS_GEM: failed to load gem_codebook_path '" << codebook_path
                                    << "': " << status.message();
                return Status::invalid_args;
            }
            training_data_.reset(raw);
            const double train_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - train_start).count();
            LOG_KNOWHERE_INFO_ << "SVS_GEM train: tier=gem codebook=loaded train_s=" << train_s;
            return Status::success;
        }

        const auto dim = dataset->GetDim();
        const auto* tokens = static_cast<const float*>(dataset->GetTensor());
        svs_runtime::GemTrainingParameters train_params{
            .num_centroids = static_cast<size_t>(g_cfg.gem_num_centroids.value()),
        };

        svs_runtime::GemTrainingData* raw = nullptr;
        svs_runtime::Status status;
        if (use_knowhere_build_pool) {
            KnowhereGemBuildThreadPool pool(ThreadPool::GetGlobalBuildThreadPool());
            status = svs_runtime::GemTrainingData::build(&raw, static_cast<size_t>(dim), num_docs, tokens, lims, pool,
                                                         train_params);
        } else {
            train_params.num_threads = GetBuildThreadPoolSize();
            status = svs_runtime::GemTrainingData::build(&raw, static_cast<size_t>(dim), num_docs, tokens, lims,
                                                         train_params);
        }
        if (!status.ok()) {
            LOG_KNOWHERE_ERROR_ << "SVS GEM codebook train error: " << status.message();
            return Status::faiss_inner_error;
        }
        training_data_.reset(raw);
        const double train_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - train_start).count();
        LOG_KNOWHERE_INFO_ << "SVS_GEM train: tier=gem codebook=trained train_s=" << train_s;

        return Status::success;
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override {
        const SvsGemConfig& g_cfg = static_cast<const SvsGemConfig&>(*cfg);

        if (g_cfg.emb_list_strategy.value_or("") != meta::EMB_LIST_STRATEGY_GEM) {
            LOG_KNOWHERE_ERROR_ << "SVS_GEM requires emb_list_strategy=gem";
            return Status::invalid_args;
        }

        const size_t* lims = dataset->Get<const size_t*>(meta::EMB_LIST_OFFSET);
        if (lims == nullptr) {
            LOG_KNOWHERE_ERROR_ << "SVS_GEM requires emb_list data (missing EMB_LIST_OFFSET)";
            return Status::invalid_args;
        }
        size_t num_docs = 0;
        try {
            num_docs = GetEmbListCount(dataset);
        } catch (const std::exception& e) {
            LOG_KNOWHERE_ERROR_ << "SVS_GEM: " << e.what();
            return Status::invalid_args;
        }

        const auto dim = dataset->GetDim();
        const auto* tokens = static_cast<const float*>(dataset->GetTensor());

        if (use_flat_tier_) {
            try {
                auto idx = std::make_unique<faiss::IndexSVSGem>(dim);
                idx->build_flat(static_cast<faiss::idx_t>(num_docs), tokens, lims);
                index_ = std::move(idx);
            } catch (const std::exception& e) {
                LOG_KNOWHERE_ERROR_ << "SVS GEM flat-tier build error: " << e.what();
                return Status::faiss_inner_error;
            }
            return Status::success;
        }

        if (!training_data_) {
            LOG_KNOWHERE_ERROR_ << "SVS_GEM add called before a successful train.";
            return Status::empty_index;
        }

        auto transport_start = str_to_gem_transport_start(g_cfg.gem_transport_start.value());
        if (!transport_start.has_value()) {
            LOG_KNOWHERE_ERROR_ << "unknown gem_transport_start: " << g_cfg.gem_transport_start.value();
            return Status::invalid_args;
        }

        try {
            auto idx = std::make_unique<faiss::IndexSVSGem>(dim);
            idx->num_centroids = g_cfg.gem_num_centroids.value();
            idx->graph_max_degree = g_cfg.svs_graph_max_degree.value();
            idx->construction_window_size = g_cfg.svs_construction_window_size.value();
            idx->alpha = g_cfg.svs_alpha.value();
            idx->transport_start = transport_start.value();
            idx->build_router = g_cfg.gem_build_router.value();
            idx->route_inserts = g_cfg.gem_route_inserts.value();
            idx->keep_tokens_for_rerank = g_cfg.gem_native_rerank.value();
            idx->qemd_skip_s = g_cfg.gem_qemd_skip_s.value();
            idx->codebook_refine_epochs = static_cast<size_t>(g_cfg.gem_codebook_refine_epochs.value());

            if (use_knowhere_build_pool) {
                KnowhereGemBuildThreadPool pool(ThreadPool::GetGlobalBuildThreadPool());
                idx->build_thread_pool = &pool;
                // idx (and its borrowed pointer) must not outlive pool; clear it before either goes
                // out of scope, on the exception path too.
                auto clear_pool = folly::makeGuard([&] { idx->build_thread_pool = nullptr; });
                idx->build(static_cast<faiss::idx_t>(num_docs), tokens, lims, training_data_.get());
            } else {
                idx->num_threads = GetBuildThreadPoolSize();
                idx->build(static_cast<faiss::idx_t>(num_docs), tokens, lims, training_data_.get());
            }
            index_ = std::move(idx);
            // The index blob embeds the fp32 centroids it was built with; the standalone codebook
            // is no longer needed once build() has consumed it.
            training_data_.reset();
        } catch (const std::exception& e) {
            LOG_KNOWHERE_ERROR_ << "SVS GEM build error: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }

    // Stage 2 of the gem strategy: exact MaxSim reads the emb_list raw token store.
    expected<DataSetPtr>
    CalcDistByStorageIds(const DataSetPtr dataset, const BitsetView& bitset, const int64_t* labels,
                         const size_t labels_len, const bool is_cosine, milvus::OpContext* op_context) const override {
        if (!emb_list_raw_index_) {
            return expected<DataSetPtr>::Err(Status::empty_index, "SVS_GEM has no emb_list raw token store");
        }
        return CalcDistByRawIndex(dataset, labels, labels_len, is_cosine, ThreadPool::GetGlobalSearchThreadPool(),
                                  op_context);
    }

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
           milvus::OpContext* op_context) const override {
        if (!index_) {
            LOG_KNOWHERE_WARNING_ << "search on empty index";
            return expected<DataSetPtr>::Err(Status::empty_index, "index not loaded");
        }

        const SvsGemConfig& g_cfg = static_cast<const SvsGemConfig&>(*cfg);
        auto k = g_cfg.k.value();

        const size_t* q_lims = dataset->Get<const size_t*>(meta::EMB_LIST_OFFSET);
        if (q_lims == nullptr) {
            LOG_KNOWHERE_ERROR_ << "SVS_GEM search requires emb_list query offsets";
            return expected<DataSetPtr>::Err(Status::emb_list_inner_error, "missing query emb_list offset");
        }
        size_t num_queries = 0;
        try {
            num_queries = GetEmbListCount(dataset);
        } catch (const std::exception& e) {
            return expected<DataSetPtr>::Err(Status::emb_list_inner_error, e.what());
        }

        const auto* tokens = static_cast<const float*>(dataset->GetTensor());

        auto ids = std::make_unique<int64_t[]>(k * num_queries);
        auto distances = std::make_unique<float[]>(k * num_queries);

        faiss::SearchParametersSVSGem sp;
        sp.search_window_size =
            std::max(static_cast<size_t>(g_cfg.svs_search_window_size.value()), static_cast<size_t>(k));
        sp.router_nprobe = static_cast<size_t>(g_cfg.gem_router_nprobe.value());
        // emb_list_rerank is the gem strategy's own request forwarded unchanged through cfg;
        // asking SVS here lets the strategy skip its own rerank when this is honored (see
        // GEM_NATIVE_RERANK_APPLIED below) so exactly one rerank runs.
        sp.native_rerank = g_cfg.emb_list_rerank.value_or(true);
        std::unique_ptr<BitsetViewIDSelector> bw_idselector;
        if (!bitset.empty() || bitset.num_bits() != 0) {
            bw_idselector = std::make_unique<BitsetViewIDSelector>(bitset);
            sp.sel = bw_idselector.get();
        }

        bool native_rerank_applied = false;
        try {
            knowhere::checkCancellation(op_context);
            index_->search_sets(static_cast<faiss::idx_t>(num_queries), tokens, q_lims, k, distances.get(), ids.get(),
                                &sp, &native_rerank_applied);
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
            return expected<DataSetPtr>::Err(Status::faiss_inner_error, e.what());
        }

        // search_sets reports qChamfer or -MaxSim distance (both smaller is closer); MAX_SIM_IP
        // expects larger is closer, and a missing result (-1 label) sorts last under that
        // convention. This negation is correct for native_rerank's -MaxSim too.
        for (int64_t i = 0; i < k * static_cast<int64_t>(num_queries); ++i) {
            distances[i] = (ids[i] < 0) ? -std::numeric_limits<float>::infinity() : -distances[i];
        }

        auto res = GenResultDataSet(static_cast<int64_t>(num_queries), k, std::move(ids), std::move(distances));
        MapSearchResultIdsToOutIds(res);
        // Tells the gem emb_list strategy whether this result is already MaxSim-ranked, so it
        // knows whether to run its own rerank; absent (false by default) for any other caller.
        res->Set(meta::GEM_NATIVE_RERANK_APPLIED, native_rerank_applied);
        return res;
    }

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "SVS_GEM does not support vector retrieval");
    }

    bool
    HasRawData(const std::string& metric_type) const override {
        return false;
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        return false;
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config>) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "GetIndexMeta not implemented");
    }

    Status
    Serialize(BinarySet& binset) const override {
        if (!index_) {
            LOG_KNOWHERE_ERROR_ << "Can not serialize empty index.";
            return Status::empty_index;
        }

        try {
            MemoryIOWriter writer;
            faiss::write_index(index_.get(), &writer);
            std::shared_ptr<uint8_t[]> data(writer.data());
            binset.Append(Type(), data, writer.tellg());
            return Status::success;
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
            return Status::faiss_inner_error;
        }
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config>) override {
        auto binary = binset.GetByNames({Type()});
        if (binary == nullptr) {
            LOG_KNOWHERE_ERROR_ << "Invalid binary set.";
            return Status::invalid_binary_set;
        }

        MemoryIOReader reader(binary->data.get(), binary->size);
        try {
            auto index = std::unique_ptr<faiss::Index>(faiss::read_index(&reader));
            if (!dynamic_cast<faiss::IndexSVSGem*>(index.get())) {
                return Status::invalid_binary_set;
            }
            index_.reset(static_cast<faiss::IndexSVSGem*>(index.release()));
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg) override {
        // No mmap path: GEM keeps the id sets, graph and centroids in memory, not the token store.
        try {
            auto index = std::unique_ptr<faiss::Index>(faiss::read_index(filename.data()));
            if (!dynamic_cast<faiss::IndexSVSGem*>(index.get())) {
                return Status::invalid_binary_set;
            }
            index_.reset(static_cast<faiss::IndexSVSGem*>(index.release()));
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "error inner faiss: " << e.what();
            return Status::faiss_inner_error;
        }

        return Status::success;
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<SvsGemConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    static Status
    StaticConfigCheck(const Config& cfg, PARAM_TYPE paramType, std::string& msg) {
        if (paramType == PARAM_TYPE::TRAIN) {
            auto& gem_cfg = static_cast<const BaseConfig&>(cfg);
            auto strategy = gem_cfg.emb_list_strategy.value_or("");
            if (strategy != meta::EMB_LIST_STRATEGY_GEM) {
                msg = "SVS_GEM requires emb_list_strategy=gem, got '" + strategy + "'";
                return Status::invalid_args;
            }
            if (!get_el_metric_type(gem_cfg.metric_type.value()).has_value()) {
                msg = "SVS_GEM requires an emb_list metric type (e.g. MAX_SIM_IP), got '" +
                      gem_cfg.metric_type.value() + "'";
                return Status::invalid_metric_type;
            }
        }
        return Status::success;
    }

    int64_t
    Dim() const override {
        if (!index_) {
            return -1;
        }
        return index_->d;
    }

    int64_t
    Size() const override {
        if (!index_) {
            return 0;
        }

        faiss::cppcontrib::knowhere::CountSizeIOWriter writer;
        faiss::write_index(index_.get(), &writer);
        return writer.total_size;
    }

    int64_t
    Count() const override {
        if (!index_) {
            return -1;
        }
        return index_->ntotal;
    }

    std::string
    Type() const override {
        return knowhere::IndexEnum::INDEX_SVS_GEM;
    }

 protected:
    std::unique_ptr<faiss::IndexSVSGem> index_;

 private:
    // Mirrors faiss::IndexSVSGem::Deleter: GemTrainingData is freed through its own
    // destroy(), not delete, to stay on the allocator the runtime created it with.
    struct TrainingDataDeleter {
        void
        operator()(svs_runtime::GemTrainingData* p) const noexcept {
            if (p) {
                svs_runtime::GemTrainingData::destroy(p);
            }
        }
    };
    // Set by Train(), consumed and cleared by a successful Add(); holds the codebook
    // between the two calls the default IndexNode::Build makes.
    std::unique_ptr<svs_runtime::GemTrainingData, TrainingDataDeleter> training_data_;
    // Set by Train() from the doc count vs. gem_flat_tier_max_docs; read by Add() to pick
    // the tier. Search/Serialize/Deserialize need no such flag: they dispatch through
    // faiss::IndexSVSGem, which tracks its own loaded tier.
    bool use_flat_tier_ = false;
};

KNOWHERE_SIMPLE_REGISTER_GLOBAL(SVS_GEM, SvsGemIndexNode, fp32,
                                knowhere::feature::EMB_LIST | knowhere::feature::FLOAT32)

}  // namespace knowhere

#endif  // defined(KNOWHERE_WITH_SVS) && defined(FAISS_SVS_HAS_GEM)
