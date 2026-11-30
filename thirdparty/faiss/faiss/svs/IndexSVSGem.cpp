/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * Portions Copyright 2025 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <faiss/svs/IndexSVSFaissUtils.h>
#include <faiss/svs/IndexSVSGem.h>

#include <faiss/impl/FaissAssert.h>

#include <svs/runtime/api_defs.h>
#include <svs/runtime/gem_index.h>

namespace faiss {
namespace {
svs_runtime::GemTransportStart to_svs_gem_transport_start(int start) {
    switch (start) {
        case 0:
            return svs_runtime::GemTransportStart::NorthWest;
        case 1:
            return svs_runtime::GemTransportStart::CheapestRow;
        default:
            FAISS_THROW_FMT(
                    "IndexSVSGem: invalid transport_start=%d (0: NorthWest, "
                    "1: CheapestRow)",
                    start);
    }
}

svs_runtime::GemBuildParameters to_gem_build_params(const IndexSVSGem& idx) {
    return svs_runtime::GemBuildParameters{
            .num_centroids = idx.num_centroids,
            .graph_max_degree = idx.graph_max_degree,
            .construction_window_size = idx.construction_window_size,
            .alpha = idx.alpha,
            .prune_to = idx.prune_to,
            .max_candidate_pool_size = idx.max_candidate_pool_size,
            .start = to_svs_gem_transport_start(idx.transport_start),
            .build_router = idx.build_router,
            .route_inserts = idx.route_inserts,
            .seed = idx.seed,
            .keep_tokens_for_rerank = idx.keep_tokens_for_rerank,
            .num_threads = idx.num_threads,
            .codebook_refine_epochs = idx.codebook_refine_epochs,
            .qemd_skip_s = idx.qemd_skip_s,
    };
}

svs_runtime::GemSearchParameters to_gem_default_search(const IndexSVSGem& idx) {
    return svs_runtime::GemSearchParameters{
            .search_window_size = idx.search_window_size,
            .router_nprobe = idx.router_nprobe,
    };
}
} // namespace

IndexSVSGem::IndexSVSGem() = default;

IndexSVSGem::IndexSVSGem(idx_t d) : Index(d, METRIC_INNER_PRODUCT) {}

IndexSVSGem::~IndexSVSGem() = default;

void IndexSVSGem::Deleter::operator()(svs_runtime::GemIndex* p) const noexcept {
    if (p) {
        auto status = svs_runtime::GemIndex::destroy(p);
        FAISS_ASSERT(status.ok());
    }
}

void IndexSVSGem::FlatDeleter::operator()(svs_runtime::GemFlatIndex* p) const noexcept {
    if (p) {
        auto status = svs_runtime::GemFlatIndex::destroy(p);
        FAISS_ASSERT(status.ok());
    }
}

bool IndexSVSGem::is_flat_tier() const {
    return static_cast<bool>(flat_impl);
}

void IndexSVSGem::build_flat(idx_t n_docs, const float* tokens, const size_t* offsets) {
    FAISS_THROW_IF_MSG(
            impl || flat_impl, "IndexSVSGem::build_flat: index already built");
    FAISS_THROW_IF_NOT_MSG(
            n_docs >= 0, "IndexSVSGem::build_flat: n_docs must be >= 0");

    svs_runtime::GemFlatIndex* raw = nullptr;
    auto status = svs_runtime::GemFlatIndex::build(
            &raw, static_cast<size_t>(d), static_cast<size_t>(n_docs), tokens, offsets);
    if (!status.ok()) {
        FAISS_THROW_MSG(status.message());
    }
    flat_impl.reset(raw);
    ntotal = n_docs;
    is_trained = true;
}

void IndexSVSGem::build(idx_t n_docs, const float* tokens, const size_t* offsets) {
    FAISS_THROW_IF_MSG(impl, "IndexSVSGem::build: index already built");
    FAISS_THROW_IF_NOT_MSG(
            n_docs >= 0, "IndexSVSGem::build: n_docs must be >= 0");

    auto build_params = to_gem_build_params(*this);
    auto default_search = to_gem_default_search(*this);

    svs_runtime::GemIndex* raw = nullptr;
    auto status = build_thread_pool != nullptr
            ? svs_runtime::GemIndex::build(
                      &raw,
                      static_cast<size_t>(d),
                      static_cast<size_t>(n_docs),
                      tokens,
                      offsets,
                      *build_thread_pool,
                      build_params,
                      default_search)
            : svs_runtime::GemIndex::build(
                      &raw,
                      static_cast<size_t>(d),
                      static_cast<size_t>(n_docs),
                      tokens,
                      offsets,
                      build_params,
                      default_search);
    if (!status.ok()) {
        FAISS_THROW_MSG(status.message());
    }
    impl.reset(raw);
    ntotal = n_docs;
    is_trained = true;
}

void IndexSVSGem::build(
        idx_t n_docs,
        const float* tokens,
        const size_t* offsets,
        const svs_runtime::GemTrainingData* training_data) {
    FAISS_THROW_IF_MSG(impl, "IndexSVSGem::build: index already built");
    FAISS_THROW_IF_NOT_MSG(
            n_docs >= 0, "IndexSVSGem::build: n_docs must be >= 0");
    FAISS_THROW_IF_NOT_MSG(
            training_data, "IndexSVSGem::build: training_data must not be null");

    auto build_params = to_gem_build_params(*this);
    auto default_search = to_gem_default_search(*this);

    svs_runtime::GemIndex* raw = nullptr;
    auto status = build_thread_pool != nullptr
            ? svs_runtime::GemIndex::build(
                      &raw,
                      static_cast<size_t>(d),
                      static_cast<size_t>(n_docs),
                      tokens,
                      offsets,
                      training_data,
                      *build_thread_pool,
                      build_params,
                      default_search)
            : svs_runtime::GemIndex::build(
                      &raw,
                      static_cast<size_t>(d),
                      static_cast<size_t>(n_docs),
                      tokens,
                      offsets,
                      training_data,
                      build_params,
                      default_search);
    if (!status.ok()) {
        FAISS_THROW_MSG(status.message());
    }
    impl.reset(raw);
    ntotal = n_docs;
    is_trained = true;
}

void IndexSVSGem::search_sets(
        idx_t n_queries,
        const float* query_tokens,
        const size_t* query_offsets,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params,
        bool* native_rerank_applied) const {
    FAISS_THROW_IF_NOT_MSG(
            impl || flat_impl, "IndexSVSGem::search_sets: index not built");
    FAISS_THROW_IF_NOT(k > 0);

    auto id_filter = make_faiss_id_filter(params);

    if (flat_impl) {
        // Gem-only params (search_window_size, router_nprobe) do not apply: no
        // graph, no router.
        auto status = flat_impl->search(
                static_cast<size_t>(n_queries),
                query_tokens,
                query_offsets,
                static_cast<size_t>(k),
                distances,
                convert_output_buffer<size_t>(
                        labels, static_cast<size_t>(n_queries * k)),
                id_filter.get());
        if (!status.ok()) {
            FAISS_THROW_MSG(status.message());
        }
        // The flat tier is exact brute-force MaxSim already: there is no
        // unreranked mode to fall back to, so any rerank request is satisfied.
        if (native_rerank_applied) {
            *native_rerank_applied = true;
        }
        return;
    }

    auto sp = svs_runtime::GemSearchParameters{
            .search_window_size = search_window_size,
            .router_nprobe = router_nprobe,
    };
    bool requested_native_rerank = false;
    if (auto gem_params = dynamic_cast<const SearchParametersSVSGem*>(params)) {
        sp.search_window_size = gem_params->search_window_size;
        sp.router_nprobe = gem_params->router_nprobe;
        requested_native_rerank = gem_params->native_rerank;
    }
    sp.native_rerank = requested_native_rerank;

    auto status = impl->search(
            static_cast<size_t>(n_queries),
            query_tokens,
            query_offsets,
            static_cast<size_t>(k),
            distances,
            convert_output_buffer<size_t>(
                    labels, static_cast<size_t>(n_queries * k)),
            &sp,
            id_filter.get());

    bool applied = requested_native_rerank && status.ok();
    if (requested_native_rerank && !status.ok() &&
        status.code == svs_runtime::ErrorCode::INVALID_ARGUMENT) {
        // Built without keep_tokens_for_rerank: retry unreranked rather than
        // throwing, so a caller that doesn't track this index's build-time
        // flag still gets a result; the first attempt did no search work. Any
        // other failure falls through and throws below, unchanged.
        sp.native_rerank = false;
        status = impl->search(
                static_cast<size_t>(n_queries),
                query_tokens,
                query_offsets,
                static_cast<size_t>(k),
                distances,
                convert_output_buffer<size_t>(
                        labels, static_cast<size_t>(n_queries * k)),
                &sp,
                id_filter.get());
        applied = false;
    }
    if (!status.ok()) {
        FAISS_THROW_MSG(status.message());
    }
    if (native_rerank_applied) {
        *native_rerank_applied = applied;
    }
}

size_t IndexSVSGem::trained_num_centroids() const {
    FAISS_THROW_IF_NOT_MSG(
            !flat_impl,
            "IndexSVSGem::trained_num_centroids: flat tier has no centroids");
    FAISS_THROW_IF_NOT_MSG(
            impl, "IndexSVSGem::trained_num_centroids: index not built");
    return impl->num_centroids();
}

size_t IndexSVSGem::memory_usage() const {
    if (flat_impl) {
        return flat_impl->get_memory_usage();
    }
    return impl ? impl->get_memory_usage() : 0;
}

void IndexSVSGem::add(idx_t /* n */, const float* /* x */) {
    FAISS_THROW_MSG("IndexSVSGem::add: not supported, use build() instead");
}

void IndexSVSGem::search(
        idx_t /* n */,
        const float* /* x */,
        idx_t /* k */,
        float* /* distances */,
        idx_t* /* labels */,
        const SearchParameters* /* params */) const {
    FAISS_THROW_MSG(
            "IndexSVSGem::search: not supported, use search_sets() instead");
}

void IndexSVSGem::reset() {
    impl.reset();
    flat_impl.reset();
    is_trained = false;
    ntotal = 0;
}

void IndexSVSGem::serialize_impl(std::ostream& out) const {
    FAISS_THROW_IF_NOT_MSG(
            impl || flat_impl, "IndexSVSGem::serialize_impl: index not built");
    auto status = flat_impl ? flat_impl->save(out) : impl->save(out);
    if (!status.ok()) {
        FAISS_THROW_MSG(status.message());
    }
}

void IndexSVSGem::deserialize_impl(std::istream& in, bool flat_tier) {
    FAISS_THROW_IF_MSG(
            impl || flat_impl,
            "IndexSVSGem::deserialize_impl: index already loaded");
    if (flat_tier) {
        svs_runtime::GemFlatIndex* raw = nullptr;
        auto status = svs_runtime::GemFlatIndex::load(&raw, in);
        if (!status.ok()) {
            FAISS_THROW_MSG(status.message());
        }
        flat_impl.reset(raw);
        return;
    }
    svs_runtime::GemIndex* raw = nullptr;
    auto status = svs_runtime::GemIndex::load(&raw, in);
    if (!status.ok()) {
        FAISS_THROW_MSG(status.message());
    }
    impl.reset(raw);
}

} // namespace faiss
