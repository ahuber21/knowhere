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

#ifndef SVS_CONFIG_H
#define SVS_CONFIG_H

#include "knowhere/config.h"

namespace knowhere {

class SvsVamanaConfig : public BaseConfig {
 public:
    // Maximum degree of the Vamana graph. Larger values produce higher-quality graphs but increase memory and build
    // time. Typical values are between 32 and 128.
    CFG_INT svs_graph_max_degree;
    // Window size used during graph construction. Larger values improve graph quality at the cost of build time.
    CFG_INT svs_construction_window_size;
    // Window size used during search. Larger values improve recall at the cost of latency.
    CFG_INT svs_search_window_size;
    // Buffer capacity for the search priority queue.
    CFG_INT svs_search_buffer_capacity;
    // Pruning parameter. Default is 1.2 for L2 distance, 0.95 for inner product.
    CFG_FLOAT svs_alpha;
    // Data storage format: "fp32", "fp16", "sqi8".
    CFG_STRING svs_storage_kind;
    // Build an immutable static Vamana index (no incremental add/remove) instead of the dynamic variant.
    CFG_BOOL svs_is_static;
    KNOWHERE_DECLARE_CONFIG(SvsVamanaConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_graph_max_degree)
            .description("maximum degree of the Vamana graph.")
            .set_default(32)
            .set_range(4, 256)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_construction_window_size)
            .description("window size used during graph construction.")
            .set_default(128)
            .set_range(1, 10000)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_search_window_size)
            .description("window size used during search.")
            .set_default(64)
            .set_range(1, 10000)
            .for_search()
            .for_range_search()
            .for_iterator();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_search_buffer_capacity)
            .description("buffer capacity for the search priority queue.")
            .set_default(64)
            .set_range(1, 10000)
            .for_search()
            .for_range_search()
            .for_iterator();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_alpha)
            .description(
                "pruning parameter for graph construction. Default depends on metric: 1.2 for L2, 0.95 for IP/COSINE.")
            .allow_empty_without_default()
            .set_range(0.0f, 10.0f)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_storage_kind)
            .description("data storage format: fp32, fp16, sqi8.")
            .set_default("fp32")
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_is_static)
            .description("build an immutable static Vamana index instead of the dynamic variant.")
            .set_default(true)
            .for_train();
    }
};

class SvsVamanaLvqConfig : public SvsVamanaConfig {
 public:
    KNOWHERE_DECLARE_CONFIG(SvsVamanaLvqConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_graph_max_degree)
            .description("maximum degree of the Vamana graph.")
            .set_range(4, 256)
            .set_default(32)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_construction_window_size)
            .description("window size used during graph construction.")
            .set_default(128)
            .set_range(1, 10000)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_search_window_size)
            .description("window size used during search.")
            .set_default(64)
            .set_range(1, 10000)
            .for_search()
            .for_range_search()
            .for_iterator();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_search_buffer_capacity)
            .description("buffer capacity for the search priority queue.")
            .set_default(64)
            .set_range(1, 10000)
            .for_search()
            .for_range_search()
            .for_iterator();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_alpha)
            .description(
                "pruning parameter for graph construction. Default depends on metric: 1.2 for L2, 0.95 for IP/COSINE.")
            .allow_empty_without_default()
            .set_range(0.0f, 10.0f)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_storage_kind)
            .description("LVQ storage format: lvq4x0, lvq4x4, lvq4x8.")
            .set_default("lvq4x4")
            .for_train();
    }
};

class SvsVamanaLeanVecConfig : public SvsVamanaConfig {
 public:
    // Dimensionality for LeanVec compression. Default is d/2 (set to 0 to use default).
    CFG_INT svs_leanvec_dim;
    // Train the LeanVec projection for out-of-distribution queries (arXiv:2312.16335).
    CFG_BOOL svs_leanvec_ood;
    KNOWHERE_DECLARE_CONFIG(SvsVamanaLeanVecConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_graph_max_degree)
            .description("maximum degree of the Vamana graph.")
            .set_range(4, 256)
            .set_default(64)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_construction_window_size)
            .description("window size used during graph construction.")
            .set_default(128)
            .set_range(1, 10000)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_search_window_size)
            .description("window size used during search.")
            .set_default(64)
            .set_range(1, 10000)
            .for_search()
            .for_range_search()
            .for_iterator();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_search_buffer_capacity)
            .description("buffer capacity for the search priority queue.")
            .set_default(64)
            .set_range(1, 10000)
            .for_search()
            .for_range_search()
            .for_iterator();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_alpha)
            .description(
                "pruning parameter for graph construction. Default depends on metric: 1.2 for L2, 0.95 for IP/COSINE.")
            .allow_empty_without_default()
            .set_range(0.0f, 10.0f)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_storage_kind)
            .description("LeanVec storage format: leanvec4x4, leanvec4x8, leanvec8x8.")
            .set_default("leanvec4x4")
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_leanvec_dim)
            .description("dimensionality for LeanVec compression. 0 means d/2.")
            .set_default(0)
            .set_range(0, 65536)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_leanvec_ood)
            .description("train the LeanVec projection for out-of-distribution queries.")
            .set_default(true)
            .for_train();
    }
};

class SvsIvfConfig : public BaseConfig {
 public:
    // Number of inverted-list centroids / clusters.
    CFG_INT svs_ivf_nlist;
    // Number of clusters probed. Larger values improve recall at the cost of latency. Applies at both build time
    // (as the index default) and search time.
    CFG_INT svs_ivf_nprobe;
    // Reranking multiplier for compressed datasets. Applies at both build time (as the index default) and search
    // time. Leave unset, or pass 0, to keep the SVS default of 1.0.
    CFG_FLOAT svs_ivf_k_reorder;
    // Data storage format: "fp32", "fp16", "sqi8".
    CFG_STRING svs_storage_kind;
    // Build an immutable static IVF index instead of the dynamic variant.
    CFG_BOOL svs_is_static;
    KNOWHERE_DECLARE_CONFIG(SvsIvfConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_ivf_nlist)
            .description("number of inverted-list centroids.")
            .set_default(1000)
            .set_range(1, 1000000)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_ivf_nprobe)
            .description("number of clusters probed during search.")
            .set_default(10)
            .set_range(1, 1000000)
            .for_train()
            .for_search()
            .for_range_search()
            .for_iterator();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_ivf_k_reorder)
            .description("reranking multiplier for compressed datasets. 0 keeps the SVS default.")
            .allow_empty_without_default()
            .set_range(0.0f, 1000.0f)
            .for_train()
            .for_search()
            .for_range_search()
            .for_iterator();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_storage_kind)
            .description("data storage format: fp32, fp16, sqi8.")
            .set_default("fp32")
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_is_static)
            .description("build an immutable static IVF index instead of the dynamic variant.")
            .set_default(true)
            .for_train();
    }
};

class SvsIvfLeanVecConfig : public SvsIvfConfig {
 public:
    // Dimensionality for LeanVec compression. Default is d/2 (set to 0 to use default).
    CFG_INT svs_leanvec_dim;
    // Train the LeanVec projection for out-of-distribution queries (arXiv:2312.16335).
    CFG_BOOL svs_leanvec_ood;
    KNOWHERE_DECLARE_CONFIG(SvsIvfLeanVecConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_storage_kind)
            .description("LeanVec storage format: leanvec4x4, leanvec4x8, leanvec8x8.")
            .set_default("leanvec4x4")
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_leanvec_dim)
            .description("dimensionality for LeanVec compression. 0 means d/2.")
            .set_default(0)
            .set_range(0, 65536)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_leanvec_ood)
            .description("train the LeanVec projection for out-of-distribution queries.")
            .set_default(true)
            .for_train();
    }
};

class SvsGemConfig : public BaseConfig {
 public:
    // Maximum degree of the GEM graph.
    CFG_INT svs_graph_max_degree;
    // Window size used during graph construction.
    CFG_INT svs_construction_window_size;
    // Pruning parameter for graph construction.
    CFG_FLOAT svs_alpha;
    // Number of coarse centroids used to quantize tokens. 0 picks a size from the token count.
    CFG_INT gem_num_centroids;
    // Entry-point transport construction: "northwest" or "cheapestrow".
    CFG_STRING gem_transport_start;
    // Train and save a router for search-time coarse-cluster routing.
    CFG_BOOL gem_build_router;
    // Route graph inserts through the router too; off keeps the reference graph unrouted.
    CFG_BOOL gem_route_inserts;
    // Window size used during search.
    CFG_INT svs_search_window_size;
    // Coarse clusters probed per query token when routing search.
    CFG_INT gem_router_nprobe;
    // Path to a codebook pretrained by GemTrainingData. Empty: train it from the segment
    // data during Train() as before.
    CFG_STRING gem_codebook_path;
    // Segments with fewer docs than this get the exact flat tier instead of a GEM graph.
    // 0 disables the flat tier (always GEM). Kept in line by hand with Milvus's
    // segment.maxSize x 0.85 (in docs): too high sends full segments to the flat tier,
    // too low makes small segments pay for a GEM build they don't need.
    CFG_INT gem_flat_tier_max_docs;
    // Keep a bf16 copy of the built tokens so search can satisfy emb_list_rerank with SVS's
    // own exact MaxSim re-rank instead of Knowhere's. Costs +50% of the fp32 token store
    // (about 15 GB at 1M passages). False reproduces pre-native-rerank behavior.
    CFG_BOOL gem_native_rerank;
    // qEMD lower-bound skip aggressiveness for search and robust prune. 0 (default): exact.
    CFG_FLOAT gem_qemd_skip_s;
    // E-means refine epochs when the index is built from a pretrained codebook
    // (gem_codebook_path). 0 (default): off, no refine.
    CFG_INT gem_codebook_refine_epochs;
    KNOWHERE_DECLARE_CONFIG(SvsGemConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_graph_max_degree)
            .description("maximum degree of the GEM graph.")
            .set_default(24)
            .set_range(4, 256)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_construction_window_size)
            .description("window size used during graph construction.")
            .set_default(80)
            .set_range(1, 10000)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_alpha)
            .description("pruning parameter for graph construction.")
            .set_default(1.2f)
            .set_range(0.0f, 10.0f)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(gem_num_centroids)
            .description("number of coarse centroids. 0 picks a size from the token count.")
            .set_default(0)
            .set_range(0, 1000000)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(gem_transport_start)
            .description("entry-point transport construction: northwest or cheapestrow.")
            .set_default("northwest")
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(gem_build_router)
            .description("train and save a router for search-time coarse-cluster routing.")
            .set_default(true)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(gem_route_inserts)
            .description("route graph inserts through the router too.")
            .set_default(false)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(svs_search_window_size)
            .description("window size used during search.")
            .set_default(1000)
            .set_range(1, 1000000)
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(gem_router_nprobe)
            .description("coarse clusters probed per query token when routing search.")
            .set_default(4)
            .set_range(0, 1000000)
            .for_search();
        KNOWHERE_CONFIG_DECLARE_FIELD(gem_codebook_path)
            .description("path to a pretrained codebook. Empty trains it from the segment data.")
            .allow_empty_without_default()
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(gem_flat_tier_max_docs)
            .description("segments with fewer docs than this get the exact flat tier. 0: always GEM.")
            .set_default(0)
            .set_range(0, 1000000000)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(gem_native_rerank)
            .description("keep bf16 tokens at build so search can use SVS's own native MaxSim rerank.")
            .set_default(true)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(gem_qemd_skip_s)
            .description("qEMD lower-bound skip aggressiveness for search and prune. 0: exact.")
            .set_default(0.0f)
            .set_range(0.0f, 10.0f)
            .for_train();
        KNOWHERE_CONFIG_DECLARE_FIELD(gem_codebook_refine_epochs)
            .description("E-means refine epochs from a pretrained codebook. 0: off.")
            .set_default(0)
            .set_range(0, 1000000)
            .for_train();
    }
};

}  // namespace knowhere
#endif /* SVS_CONFIG_H */
