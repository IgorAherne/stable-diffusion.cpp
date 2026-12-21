#include <algorithm>
#include <cstdlib>
#include <exception>
#include <map>
#include <utility>

#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "core/ggml_tensor_utils.h"
#include "core/layer_split_partition.h"
#include "core/segment_graph_bindings.h"
#include "core/segment_weight_pipeline.h"

using namespace sd;

ggml_tensor* ggml_ext_attention_ext(GGMLRunnerContext* ctx,
                                    ggml_tensor* q,
                                    ggml_tensor* k,
                                    ggml_tensor* v,
                                    int64_t n_head,
                                    ggml_tensor* mask,
                                    bool skip_reshape,
                                    bool flash_attn,
                                    float kv_scale,
                                    bool* used_flash_attn,
                                    bool strided_f32_v) {
    if (ctx->attn_scale > 0.f) {
        kv_scale = ctx->attn_scale;
    }
    return ggml_ext_attention_ext(ctx->ggml_ctx, ctx->backend, q, k, v, n_head, mask, skip_reshape, flash_attn, kv_scale, ctx->sage_attn_enabled, used_flash_attn, strided_f32_v);
}

void GGMLRunner::alloc_params_ctx() {
    ggml_init_params params;
    params.mem_size   = static_cast<size_t>(MAX_PARAMS_TENSOR_NUM * ggml_tensor_overhead());
    params.mem_buffer = nullptr;
    params.no_alloc   = true;

    params_ctx = ggml_init(params);
    GGML_ASSERT(params_ctx != nullptr);
    params_tensor_set_.clear();
    params_tensor_set_dirty_ = true;
    kind_params_.clear();
    prefetched_params_.clear();
}

void GGMLRunner::free_params_ctx() {
    if (params_ctx != nullptr) {
        ggml_free(params_ctx);
        params_ctx = nullptr;
    }
    params_tensor_set_.clear();
    params_tensor_set_dirty_ = true;
    kind_params_.clear();
    prefetched_params_.clear();
}

void GGMLRunner::alloc_compute_ctx() {
    ggml_init_params params;
    params.mem_size   = static_cast<size_t>(ggml_tensor_overhead() * MAX_GRAPH_SIZE + ggml_graph_overhead());
    params.mem_buffer = nullptr;
    params.no_alloc   = true;

    compute_ctx = ggml_init(params);
    GGML_ASSERT(compute_ctx != nullptr);
}

void GGMLRunner::free_compute_ctx() {
    debug_tensors.clear();
    if (compute_ctx != nullptr) {
        ggml_free(compute_ctx);
        compute_ctx = nullptr;
    }
    backend_tensor_data_map.clear();
}

void GGMLRunner::rebuild_params_tensor_set() {
    if (!params_tensor_set_dirty_) {
        return;
    }
    params_tensor_set_.clear();
    if (params_ctx == nullptr) {
        return;
    }
    for (ggml_tensor* t = ggml_get_first_tensor(params_ctx); t != nullptr; t = ggml_get_next_tensor(params_ctx, t)) {
        params_tensor_set_.insert(t);
    }
    params_tensor_set_dirty_ = false;
}

ggml_tensor* GGMLRunner::canonical_param_tensor(ggml_tensor* tensor) {
    for (auto* current = tensor; current != nullptr; current = current->view_src) {
        if (params_tensor_set_.count(current) != 0)
            return current;
    }
    return nullptr;
}

std::vector<ggml_tensor*> GGMLRunner::collect_used_param_tensors(ggml_cgraph* gf) {
    std::vector<ggml_tensor*> used_params;
    rebuild_params_tensor_set();
    if (gf == nullptr || params_tensor_set_.empty()) {
        return used_params;
    }

    std::unordered_set<const ggml_tensor*> seen_params;
    const int n_leafs = sd::ggml_graph_cut::leaf_count(gf);
    seen_params.reserve(static_cast<size_t>(n_leafs));
    for (int i = 0; i < n_leafs; ++i) {
        ggml_tensor* leaf       = sd::ggml_graph_cut::leaf_tensor(gf, i);
        ggml_tensor* param_leaf = canonical_param_tensor(leaf);
        if (param_leaf != nullptr &&
            seen_params.insert(param_leaf).second) {
            used_params.push_back(param_leaf);
        }
    }
    return used_params;
}

void GGMLRunner::evict_compute_backend_param_tensors(const std::vector<ggml_tensor*>& tensors) {
    if (tensors.empty()) {
        return;
    }
    auto manager = residency_manager.lock();
    if (manager != nullptr) {
        manager->evict_compute_backend_params(tensors);
    }
}

void GGMLRunner::prepare_build_in_tensor_before() {
    one_tensor = ggml_new_tensor_1d(compute_ctx, GGML_TYPE_F32, 1);
    ggml_set_name(one_tensor, "ggml_runner_build_in_tensor:one");
    set_backend_tensor_data(one_tensor, one_vec.data());

    zero_int_tensor = ggml_new_tensor_1d(compute_ctx, GGML_TYPE_I32, 1);
    ggml_set_name(zero_int_tensor, "ggml_runner_build_in_tensor:zero_int");
    set_backend_tensor_data(zero_int_tensor, zero_int_vec.data());
}

void GGMLRunner::prepare_build_in_tensor_after(ggml_cgraph* gf) {
    ggml_build_forward_expand(gf, one_tensor);
    ggml_build_forward_expand(gf, zero_int_tensor);
}

ggml_cgraph* GGMLRunner::new_graph_custom(size_t graph_size) {
    if (weight_adapter) {
        graph_size += weight_adapter->get_extra_graph_size();
    }
    return ggml_new_graph_custom(compute_ctx, graph_size, false);
}

ggml_cgraph* GGMLRunner::get_compute_graph(get_graph_cb_t get_graph) {
    prepare_build_in_tensor_before();
    ggml_cgraph* gf = get_graph();
    if (gf == nullptr) {
        return nullptr;
    }
    if (ggml_graph_n_nodes(gf) > 0) {
        auto result = ggml_graph_node(gf, -1);
        ggml_set_name(result, final_result_name.c_str());
    }
    for (const auto& entry : debug_tensors) {
        if (entry.first != nullptr) {
            ggml_build_forward_expand(gf, entry.first);
        }
    }
    for (const auto& entry : cache_.outputs()) {
        if (entry.second != nullptr) {
            ggml_build_forward_expand(gf, entry.second);
        }
    }
    prepare_build_in_tensor_after(gf);
    return gf;
}

bool GGMLRunner::prepare_compute_graph(get_graph_cb_t get_graph,
                                       ggml_cgraph** gf_out) {
    GGML_ASSERT(gf_out != nullptr);

    reset_compute_ctx();
    ggml_cgraph* gf = get_compute_graph(get_graph);
    if (gf == nullptr) {
        free_compute_ctx();
        return false;
    }

    *gf_out = gf;
    return true;
}

ggml_backend_t GGMLRunner::backend_for_weight(const ggml_tensor* tensor) const {
    if (tensor == nullptr || tensor->buffer == nullptr) {
        return nullptr;
    }
    if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        ggml_backend_buffer_is_host(tensor->buffer)) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
    if (dev == nullptr) {
        return nullptr;
    }
    if (ggml_backend_get_device(runtime_backend) == dev) {
        return runtime_backend;
    }
    for (ggml_backend_t backend : extra_runtime_backends) {
        if (ggml_backend_get_device(backend) == dev) {
            return backend;
        }
    }
    return nullptr;
}

void GGMLRunner::pin_multi_device_nodes(ggml_backend_sched_t sched, ggml_cgraph* gf, ggml_cgraph* original_graph) {
    if (sched == nullptr || gf == nullptr) {
        return;
    }
    ggml_backend_t current = runtime_backend;
    const int n_nodes      = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n_nodes; i++) {
        ggml_tensor* node    = ggml_graph_node(gf, i);
        auto node_assignment = graph_cut_layer_split_node_assignments_.find(original_graph == nullptr ? node : ggml_graph_node(original_graph, i));
        if (node_assignment != graph_cut_layer_split_node_assignments_.end()) {
            current = node_assignment->second;
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            ggml_backend_t weight_backend = backend_for_weight(node->src[s]);
            if (weight_backend != nullptr) {
                if (node_assignment == graph_cut_layer_split_node_assignments_.end()) {
                    current = weight_backend;
                }
            }
        }
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (ggml_backend_supports_op(current, node)) {
            ggml_backend_sched_set_tensor_backend(sched, node, current);
        }
    }
}

size_t GGMLRunner::retained_runtime_buffer_bytes(ggml_backend_t backend) const {
    backend      = backend == nullptr ? runtime_backend : backend;
    size_t bytes = workspace_.bytes(backend);
    if (backend == runtime_backend) {
        const size_t cache_bytes = cache_.resident_bytes(ggml_backend_get_device(backend));
        bytes                    = cache_bytes > SIZE_MAX - bytes ? SIZE_MAX : bytes + cache_bytes;
        const size_t cut_bytes   = cut_cache_.resident_bytes(ggml_backend_get_device(backend));
        bytes                    = cut_bytes > SIZE_MAX - bytes ? SIZE_MAX : bytes + cut_bytes;
    }
    return bytes;
}

void GGMLRunner::sync_runtime_residency() {
    if (auto manager = residency_manager.lock()) {
        manager->update_runtime_residency(reinterpret_cast<uintptr_t>(this),
                                          runtime_backend, retained_runtime_buffer_bytes());
        for (auto backend : extra_runtime_backends) {
            manager->update_runtime_residency(reinterpret_cast<uintptr_t>(this),
                                              backend, retained_runtime_buffer_bytes(backend));
        }
    }
}

std::optional<sd::Tensor<float>> GGMLRunner::read_graph_tensor(ggml_tensor* tensor, const char* label) {
    if (tensor == nullptr) {
        LOG_ERROR("%s %s tensor is null", get_desc().c_str(), label);
        return std::nullopt;
    }
    if (tensor->type != GGML_TYPE_F32) {
        LOG_ERROR("%s %s tensor type mismatch: got %s",
                  get_desc().c_str(),
                  label,
                  ggml_type_name(tensor->type));
        return std::nullopt;
    }
    ggml_backend_buffer_t buf = sd::ggml_graph_cut::tensor_buffer(tensor);
    if (buf == nullptr) {
        LOG_ERROR("%s %s tensor buffer missing: name=%s op=%s buffer=%p view_src=%p view_src_buffer=%p data=%p",
                  get_desc().c_str(),
                  label,
                  tensor->name[0] != '\0' ? tensor->name : "<unnamed>",
                  ggml_op_name(tensor->op),
                  tensor->buffer,
                  tensor->view_src,
                  tensor->view_src ? tensor->view_src->buffer : nullptr,
                  tensor->data);
        return std::nullopt;
    }

    return sd::make_sd_tensor_from_ggml<float>(tensor);
}

void GGMLRunner::copy_data_to_backend_tensor(ggml_cgraph* gf, bool clear_after_copy) {
    GGML_ASSERT(gf != nullptr);
    std::unordered_set<const ggml_tensor*> graph_tensor_set;
    const int n_leafs = sd::ggml_graph_cut::leaf_count(gf);
    const int n_nodes = ggml_graph_n_nodes(gf);
    graph_tensor_set.reserve(static_cast<size_t>(n_leafs + n_nodes));
    for (int i = 0; i < n_leafs; ++i) {
        graph_tensor_set.insert(sd::ggml_graph_cut::leaf_tensor(gf, i));
    }
    for (int i = 0; i < n_nodes; ++i) {
        graph_tensor_set.insert(ggml_graph_node(gf, i));
    }

    for (auto& kv : backend_tensor_data_map) {
        auto tensor = kv.first;
        auto data   = kv.second;
        if (tensor == nullptr || data == nullptr) {
            continue;
        }
        const char* name = ggml_get_name(tensor);
        if (graph_tensor_set.find(tensor) == graph_tensor_set.end()) {
            continue;
        }
        if (tensor->buffer == nullptr) {
            LOG_WARN("%s skip backend tensor copy: tensor buffer not set, name='%s', ne=[%lld,%lld,%lld,%lld], type=%s",
                     get_desc().c_str(),
                     name != nullptr ? name : "",
                     (long long)tensor->ne[0],
                     (long long)tensor->ne[1],
                     (long long)tensor->ne[2],
                     (long long)tensor->ne[3],
                     ggml_type_name(tensor->type));
            continue;
        }

        ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (buf == nullptr) {
            LOG_WARN("%s graph exec skip tensor copy: name=%s op=%s reason=buffer_not_set data=%p view_src=%p view_src_buffer=%p",
                     get_desc().c_str(),
                     tensor && tensor->name[0] != '\0' ? tensor->name : "<unnamed>",
                     tensor ? ggml_op_name(tensor->op) : "<null>",
                     data,
                     tensor ? tensor->view_src : nullptr,
                     (tensor && tensor->view_src) ? tensor->view_src->buffer : nullptr);
            continue;
        }

        ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor));
    }

    if (clear_after_copy) {
        backend_tensor_data_map.clear();
    }
}

const GGMLRunner::GraphCutPlan& GGMLRunner::resolve_graph_cut_plan(ggml_cgraph* gf) {
    GGML_ASSERT(gf != nullptr);
    return sd::ggml_graph_cut::resolve_plan(runtime_backend,
                                            gf,
                                            &graph_cut_plan_cache_,
                                            params_tensor_set_,
                                            get_desc().c_str());
}

const GGMLRunner::GraphCutPlan& GGMLRunner::resolve_graph_cut_layer_split_plan(ggml_cgraph* gf) {
    return resolve_graph_cut_plan(gf);
}

bool GGMLRunner::assign_graph_cut_layer_split_backends(ggml_cgraph* gf) {
    graph_cut_layer_split_node_assignments_.clear();
    if (!graph_cut_layer_split_enabled) {
        return true;
    }
    if (!is_multi_device()) {
        LOG_ERROR("%s graph-cut layer split requires multiple runtime backends", get_desc().c_str());
        return false;
    }

    const auto& plan = resolve_graph_cut_layer_split_plan(gf);
    if (!plan.valid || !plan.has_cuts || plan.segments.size() <= 1) {
        auto manager = residency_manager.lock();
        if (manager == nullptr) {
            LOG_ERROR("%s weight manager is not set for graph-cut layer split", get_desc().c_str());
            return false;
        }
        std::vector<ggml_tensor*> graph_params = collect_used_param_tensors(gf);
        if (!graph_params.empty() &&
            !manager->assign_compute_backend(graph_params, runtime_backend)) {
            LOG_ERROR("%s graph-cut layer split failed to assign unmarked graph params to %s",
                      get_desc().c_str(),
                      sd::layer_split_backend_device_display_name(runtime_backend).c_str());
            return false;
        }
        for (ggml_tensor* param : graph_params) {
            if (param != nullptr) {
                graph_cut_layer_split_assignments_[param] = runtime_backend;
            }
        }
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; i++) {
            ggml_tensor* node = ggml_graph_node(gf, i);
            if (node != nullptr) {
                graph_cut_layer_split_node_assignments_[node] = runtime_backend;
            }
        }
        if (!graph_cut_layer_split_primary_notice_logged_) {
            LOG_WARN("%s graph-cut layer split: graph has no mark_graph_cut segments; using primary backend %s for %zu graph params",
                     get_desc().c_str(),
                     sd::layer_split_backend_device_display_name(runtime_backend).c_str(),
                     graph_params.size());
            graph_cut_layer_split_primary_notice_logged_ = true;
        } else {
            LOG_VERBOSE("%s graph-cut layer split: graph has no mark_graph_cut segments; using primary backend %s for %zu graph params",
                        get_desc().c_str(),
                        sd::layer_split_backend_device_display_name(runtime_backend).c_str(),
                        graph_params.size());
        }
        return true;
    }

    std::vector<ggml_backend_t> split_backends;
    split_backends.reserve(extra_runtime_backends.size() + 1);
    split_backends.push_back(runtime_backend);
    for (ggml_backend_t backend : extra_runtime_backends) {
        if (backend != nullptr) {
            split_backends.push_back(backend);
        }
    }

    auto manager = residency_manager.lock();
    if (manager == nullptr) {
        LOG_ERROR("%s weight manager is not set for graph-cut layer split", get_desc().c_str());
        return false;
    }

    sd::GraphCutLayerSplitAssignment assignment;
    auto canonicalize_param = [this](ggml_tensor* tensor) {
        return canonical_param_tensor(tensor);
    };
    if (!sd::partition_graph_cut_layer_split(get_desc().c_str(),
                                             gf,
                                             plan,
                                             split_backends,
                                             graph_cut_layer_split_backend_vram_limits_,
                                             max_graph_vram_bytes,
                                             graph_cut_layer_split_assignments_,
                                             canonicalize_param,
                                             &assignment)) {
        return false;
    }

    for (size_t i = 0; i < split_backends.size(); i++) {
        if (assignment.tensors_by_backend[i].empty()) {
            continue;
        }
        if (!manager->assign_compute_backend(assignment.tensors_by_backend[i], split_backends[i])) {
            LOG_ERROR("%s graph-cut layer split failed to assign params to %s",
                      get_desc().c_str(),
                      sd::layer_split_backend_device_display_name(split_backends[i]).c_str());
            return false;
        }
    }

    graph_cut_layer_split_node_assignments_ = std::move(assignment.node_assignments);
    sd::log_graph_cut_layer_split_assignment(get_desc().c_str(), split_backends, assignment);

    return true;
}

bool GGMLRunner::runner_start() {
    if (runner_started_) {
        return true;
    }
    cache_.retain([this](const std::string& name) { return retain_cache_entry(name); });
    workspace_.set_extra_backends(extra_runtime_backends);
    if (auto manager = residency_manager.lock()) {
        // (replaces the retained cache's reclaimer, if offered: what a run uses must stay)
        manager->set_workspace_reclaimer(reinterpret_cast<uintptr_t>(this), [this]() {
            if (!workspace_.release()) {
                return false;
            }
            sync_runtime_residency();
            return true;
        });
    }
    retained_cache_reclaimer_ = false;
    runner_started_           = true;
    return true;
}

void GGMLRunner::offer_retained_cache(bool offered) {
    retained_cache_offers_ = std::max(0, retained_cache_offers_ + (offered ? 1 : -1));
    update_retained_cache_reclaimer();
}

void GGMLRunner::update_retained_cache_reclaimer() {
    auto manager = residency_manager.lock();
    if (runner_started_ || manager == nullptr) {
        return;
    }
    const uintptr_t owner = reinterpret_cast<uintptr_t>(this);
    if (retained_cache_offers_ > 0 && !retained_cache_reclaimer_ && !cache_.empty()) {
        manager->set_workspace_reclaimer(owner, [this]() {
            // Idle: no graph refers to the entries (a run replaces this reclaimer at runner_start).
            const size_t bytes = cache_.resident_bytes(ggml_backend_get_device(runtime_backend));
            // SD_PARK_RETAINED_CACHE=1: the entries' bytes go to RAM instead (the same bytes come back when the next
            // run asks for them: a re-roll then skips recomputing them, at the price of that much RAM meanwhile).
            static const bool park = [] {
                const char* value = std::getenv("SD_PARK_RETAINED_CACHE");
                return value != nullptr && std::atoi(value) == 1;
            }();
            if (park && bytes == 0 && cache_.parked_bytes() > 0) {
                return true;  // parked already: nothing of it on the device
            }
            if (park && bytes > 0) {
                const int64_t t0 = ggml_time_us();
                // (all of it, or it is all dropped below: an entry left on the device would keep the room taken)
                if (cache_.park() && cache_.resident_bytes(ggml_backend_get_device(runtime_backend)) == 0) {
                    sync_runtime_residency();
                    LOG_VERBOSE("%s parked %.2f MB of cached tensors kept for its next run in RAM (%.0f ms): another "
                                "runner needs the memory",
                                get_desc().c_str(), bytes / (1024.0 * 1024.0), (ggml_time_us() - t0) / 1e3);
                    return true;
                }
            }
            cache_.clear();
            sync_runtime_residency();
            LOG_VERBOSE("%s dropped %.2f MB of cached tensors kept for its next run: another runner needs the memory",
                        get_desc().c_str(), bytes / (1024.0 * 1024.0));
            return true;
        });
        retained_cache_reclaimer_ = true;
    } else if (retained_cache_offers_ == 0 && retained_cache_reclaimer_) {
        manager->remove_runtime_owner(owner);  // the reclaimer, and the residency entry, re-added next
        retained_cache_reclaimer_ = false;
        sync_runtime_residency();
    }
}

void GGMLRunner::runner_end() {
    GGML_ASSERT(!graph_active_);
    // Also a run that never started (a request that returned before this runner's first graph): the copy would
    // otherwise stay on the card, counted and protected, until a later graph took it.
    drop_pending_prefetch();
    if (!runner_started_) {
        return;
    }
    workspace_.release();
    cache_.graph_end(false);
    cache_.retain([this](const std::string& name) { return retain_cache_entry(name); });
    logged_compute_bytes_.clear();
    logged_segment_count_ = 0;
    if (auto manager = residency_manager.lock()) {
        manager->clear_prefetched_params(reinterpret_cast<uintptr_t>(this));
        std::vector<ggml_tensor*> tensors;
        for (auto tensor : params_tensor_set_) {
            auto* parameter = manager->resolve_param_tensor(const_cast<ggml_tensor*>(tensor));
            if (parameter != nullptr)
                tensors.push_back(parameter);
        }
        if (manager->keeps_staged_params()) {
            // unpinned, still on the card: the next run finds them there, another runner short of memory evicts them
            manager->release_compute_backend_params(tensors);
        } else {
            manager->evict_compute_backend_params(tensors);
        }
        manager->remove_runtime_owner(reinterpret_cast<uintptr_t>(this));
    }
    runner_started_ = false;
    if (!cache_.empty()) {
        // The retained entries stay on the device: the other runners' capacity checks count them.
        sync_runtime_residency();
        update_retained_cache_reclaimer();
    }
}

GGMLRunner::GGMLRunner(ggml_backend_t backend,
                       std::shared_ptr<DeviceResidencyManager> manager)
    : runtime_backend(backend),
      cache_(backend),
      cut_cache_(backend),
      workspace_(backend),
      residency_manager(manager) {
    GGML_ASSERT(runtime_backend != nullptr);
    alloc_params_ctx();
}

GGMLRunner::~GGMLRunner() {
    runner_end();
    if (!cache_.empty() || retained_cache_reclaimer_) {
        // Retained entries registered for an idle runner (see retain_cache_entry): their memory goes with the cache.
        if (auto manager = residency_manager.lock()) {
            manager->remove_runtime_owner(reinterpret_cast<uintptr_t>(this));
        }
    }
    free_compute_ctx();
    free_params_ctx();
}

GGMLRunnerContext GGMLRunner::get_context(ggml_cgraph* graph) {
    GGMLRunnerContext runner_ctx;
    runner_ctx.ggml_ctx              = compute_ctx;
    runner_ctx.graph                 = graph;
    runner_ctx.backend               = runtime_backend;
    runner_ctx.flash_attn_enabled    = flash_attn_enabled;
    runner_ctx.sage_attn_enabled     = sage_attn_enabled;
    runner_ctx.linear_scale          = linear_scale;
    runner_ctx.attn_scale            = attn_scale;
    runner_ctx.conv2d_direct_enabled = conv2d_direct_enabled;
    runner_ctx.conv3d_direct_enabled = conv3d_direct_enabled;
    runner_ctx.circular_x_enabled    = circular_x_enabled;
    runner_ctx.circular_y_enabled    = circular_y_enabled;
    runner_ctx.weight_adapter        = weight_adapter;
    runner_ctx.debug_tensors         = &debug_tensors;
    runner_ctx.get_cache_tensor      = [this](const std::string& name) {
        ggml_tensor* tensor = this->get_cache_tensor_by_name(name);
        return tensor != nullptr ? tensor : this->stand_in_for(name);
    };
    runner_ctx.cache_tensor = [this, graph](const std::string& name, ggml_tensor* tensor) {
        this->cache(name, tensor, graph);
    };
    runner_ctx.set_backend_tensor_data = [this](ggml_tensor* tensor, const void* data) {
        this->set_backend_tensor_data(tensor, data);
    };
    return runner_ctx;
}

void GGMLRunner::reset_compute_ctx() {
    free_compute_ctx();
    alloc_compute_ctx();
}

void GGMLRunner::free_cache_ctx_and_buffer() {
    cache_.clear();
    sync_runtime_residency();
}

void GGMLRunner::set_backend_tensor_data(ggml_tensor* tensor, const void* data) {
    // The scheduler only allocates standalone data tensors when they are
    // marked as graph inputs. The flag is harmless for single-backend graphs.
    ggml_set_input(tensor);
    backend_tensor_data_map[tensor] = data;
}

ggml_tensor* GGMLRunner::to_backend(ggml_tensor* tensor) {
    GGML_ASSERT(compute_ctx != nullptr);
    if (tensor == nullptr) {
        return nullptr;
    }
    // it's performing a compute, check if backend isn't cpu
    if (!sd_backend_is_cpu(runtime_backend) && (tensor->buffer == nullptr || ggml_backend_buffer_is_host(tensor->buffer))) {
        // pass input tensors to gpu memory
        auto backend_tensor = ggml_dup_tensor(compute_ctx, tensor);

        set_backend_tensor_data(backend_tensor, tensor->data);
        return backend_tensor;
    } else {
        return tensor;
    }
}

void GGMLRunner::cache(const std::string name, ggml_tensor* tensor, ggml_cgraph* graph) {
    if (tensor != nullptr && tensor->view_src != nullptr) {
        tensor = ggml_cont(compute_ctx, tensor);
    }
    if (tensor != nullptr) {
        ggml_set_output(tensor);
    }
    cache_.stage(name, tensor);
    if (graph != nullptr && tensor != nullptr) {
        // Schedule the cache output here so its source can be reused before graph end.
        ggml_build_forward_expand(graph, tensor);
    }
}

std::optional<sd::Tensor<float>> GGMLRunner::compute(get_graph_cb_t get_graph,
                                                     int n_threads,
                                                     bool auto_runner_end,
                                                     bool no_return,
                                                     const std::function<bool()>& read_outputs) {
    last_compute_status_ = GGML_STATUS_FAILED;
    if (graph_active_) {
        LOG_ERROR("%s does not support reentrant graph execution", get_desc().c_str());
        return std::nullopt;
    }
    if (!runner_start()) {
        runner_end();
        return std::nullopt;
    }
    struct RunnerEndGuard {
        GGMLRunner& runner;
        bool enabled;
        ~RunnerEndGuard() {
            if (enabled) {
                runner.runner_end();
            }
        }
    } runner_guard{*this, auto_runner_end};
    graph_active_ = true;
    bool success  = false;
    struct GraphEndGuard {
        GGMLRunner& runner;
        const bool& success;
        ~GraphEndGuard() {
            if (!runner.workspace_.segment_end()) {
                runner.last_compute_status_ = GGML_STATUS_FAILED;
            }
            runner.cache_.graph_end(false);
            runner.cut_cache_.clear();
            runner.free_compute_ctx();
            runner.graph_active_ = false;
            if (!success) {
                runner.workspace_.release();
            }
            runner.sync_runtime_residency();
        }
    } graph_guard{*this, success};

    ggml_cgraph* graph = nullptr;
    if (!prepare_compute_graph(get_graph, &graph)) {
        return std::nullopt;
    }
    collect_graph_params(graph);
    std::optional<sd::Tensor<float>> output;
    try {
        output = execute_graph(graph, n_threads, no_return, read_outputs);
    } catch (const std::bad_alloc&) {
        last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
        LOG_ERROR("%s graph allocation failed", get_desc().c_str());
        return std::nullopt;
    } catch (const std::exception& error) {
        last_compute_status_ = GGML_STATUS_FAILED;
        LOG_ERROR("%s graph execution failed on %s: %s", get_desc().c_str(),
                  ggml_backend_name(runtime_backend), error.what());
        return std::nullopt;
    }
    success = output.has_value();
    if (success) {
        cache_.graph_end(true);
        last_compute_status_ = GGML_STATUS_SUCCESS;
    }
    return output;
}

void GGMLRunner::set_graph_cut_layer_split_enabled(bool enabled) {
    graph_cut_layer_split_enabled = enabled;
    if (!enabled) {
        graph_cut_layer_split_assignments_.clear();
        graph_cut_layer_split_node_assignments_.clear();
        graph_cut_layer_split_primary_notice_logged_ = false;
    }
}

void GGMLRunner::set_graph_cut_layer_split_backend_vram_limits(const std::vector<size_t>& limits) {
    graph_cut_layer_split_backend_vram_limits_ = limits;
    graph_cut_layer_split_assignments_.clear();
    graph_cut_layer_split_node_assignments_.clear();
    graph_cut_layer_split_primary_notice_logged_ = false;
}

void GGMLRunner::set_runtime_backends(const std::vector<ggml_backend_t>& backends) {
    extra_runtime_backends.clear();
    for (ggml_backend_t backend : backends) {
        if (backend == nullptr || backend == runtime_backend) {
            continue;
        }
        if (std::find(extra_runtime_backends.begin(), extra_runtime_backends.end(), backend) ==
            extra_runtime_backends.end()) {
            extra_runtime_backends.push_back(backend);
        }
    }
    workspace_.set_extra_backends(extra_runtime_backends);
    graph_cut_layer_split_assignments_.clear();
    graph_cut_layer_split_node_assignments_.clear();
    graph_cut_layer_split_primary_notice_logged_ = false;
}

static size_t add_bytes(size_t a, size_t b) {
    return b > SIZE_MAX - a ? SIZE_MAX : a + b;
}

// Kept free by plans made before a graph runs, for the drift between their estimates and its allocations; execution
// keeps the normal limits.
static constexpr size_t PLANNING_HEADROOM = 128ULL * 1024ULL * 1024ULL;

ComputeWorkspace::Measurement GGMLRunner::measure(ggml_cgraph* graph, size_t direct_bytes) {
    auto external_backend = [&](const ggml_tensor* tensor) -> ggml_backend_t {
        if (!params_tensor_set_.count(tensor)) {
            return nullptr;
        }
        auto placement = graph_cut_layer_split_assignments_.find(tensor);
        return placement == graph_cut_layer_split_assignments_.end() ? runtime_backend : placement->second;
    };
    auto assign_nodes = [&](ggml_backend_sched_t scheduler, ggml_cgraph* copy) {
        pin_multi_device_nodes(scheduler, copy, graph);
    };
    return workspace_.measure(graph, direct_bytes, external_backend, assign_nodes);
}

size_t GGMLRunner::new_scratch_bytes(ggml_cgraph* graph) const {
    const size_t scratch_bytes = sd_backend_graph_scratch_bytes(runtime_backend, graph);
    auto manager               = residency_manager.lock();
    const size_t kept_scratch  = manager != nullptr ? manager->compute_backend_scratch_bytes(runtime_backend) : 0;
    return scratch_bytes > kept_scratch ? scratch_bytes - kept_scratch : 0;
}

std::vector<DeviceMemoryRequest> GGMLRunner::memory_requests(
    const std::vector<BackendBufferSize>& sizes,
    size_t pending_cache_bytes,
    size_t scratch_bytes) const {
    std::vector<DeviceMemoryRequest> requests;
    for (const auto& size : sizes) {
        const size_t retained    = retained_runtime_buffer_bytes(size.backend);
        const size_t reusable    = workspace_.bytes(size.backend);
        const size_t cache_bytes = size.backend == runtime_backend ? pending_cache_bytes : 0;
        const size_t pending     = add_bytes(size.bytes > reusable ? size.bytes - reusable : 0, cache_bytes);
        size_t limit             = max_graph_vram_bytes;
        if (is_multi_device()) {
            size_t index = 0;
            if (size.backend != runtime_backend) {
                auto position = std::find(extra_runtime_backends.begin(), extra_runtime_backends.end(), size.backend);
                index         = static_cast<size_t>(position - extra_runtime_backends.begin()) + 1;
            }
            if (index < graph_cut_layer_split_backend_vram_limits_.size()) {
                limit = graph_cut_layer_split_backend_vram_limits_[index];
            }
        }
        requests.push_back({size.backend, reinterpret_cast<uintptr_t>(this), pending,
                            retained, limit, size.backend == runtime_backend ? scratch_bytes : 0});
    }
    return requests;
}

bool GGMLRunner::fits(const std::vector<DeviceMemoryRequest>& requests,
                      const std::vector<ggml_tensor*>& params) const {
    auto manager = residency_manager.lock();
    if (manager == nullptr) {
        return params.empty();
    }
    for (const auto& request : requests) {
        if (!manager->fits_compute_backend_capacity(request, params)) {
            return false;
        }
    }
    return true;
}

void GGMLRunner::collect_graph_params(ggml_cgraph* graph) {
    params_tensor_set_dirty_ = true;
    rebuild_params_tensor_set();
    if (auto manager = residency_manager.lock()) {
        for (int i = 0; i < sd::ggml_graph_cut::leaf_count(graph); ++i) {
            auto* parameter = manager->resolve_param_tensor(sd::ggml_graph_cut::leaf_tensor(graph, i));
            if (parameter != nullptr)
                params_tensor_set_.insert(parameter);
        }
    }
}

bool GGMLRunner::can_run_segmented(const GraphCutPlan& plan) const {
    auto manager = residency_manager.lock();
    return !is_multi_device() && !sd_backend_is_cpu(runtime_backend) &&
           manager != nullptr && manager->segmented_compute_enabled() &&
           plan.valid && plan.has_cuts && plan.segments.size() > 1;
}

ggml_tensor* GGMLRunner::stand_in_for(const std::string& name) {
    ggml_tensor* tensor = stand_in_ ? stand_in_(compute_ctx, name) : nullptr;
    if (tensor != nullptr) {
        stand_ins_.insert(tensor);
    }
    return tensor;
}

static size_t tensor_bytes(const std::vector<ggml_tensor*>& tensors) {
    size_t bytes = 0;
    for (const ggml_tensor* tensor : tensors) {
        bytes = add_bytes(bytes, ggml_nbytes(tensor));
    }
    return bytes;
}

// A plan counts the stand-ins among a graph's inputs in its compute buffer; the graph that will run reads cache
// entries in their place.
static size_t compute_bytes_without(size_t stand_in_bytes, size_t compute_buffer_size) {
    return compute_buffer_size > stand_in_bytes ? compute_buffer_size - stand_in_bytes : 0;
}

// What a graph, or one segment of it, holds on the runtime device while it runs.
static size_t held_bytes(size_t compute_bytes, size_t weight_bytes, size_t cut_bytes, size_t cache_bytes) {
    return add_bytes(add_bytes(compute_bytes, weight_bytes), add_bytes(cut_bytes, cache_bytes));
}

size_t GGMLRunner::segmented_peak_bytes(ggml_cgraph* graph, const GraphCutPlan& plan, size_t cache_bytes) {
    const auto cut_bytes = cut_cache_.foresee_resident_bytes(graph, plan);
    size_t peak_bytes    = 0;
    for (size_t index = 0; index < plan.segments.size(); ++index) {
        const auto& segment           = plan.segments[index];
        ggml_context* segment_context = nullptr;
        auto segment_graph            = ggml_graph_cut::build_segment_graph(graph, segment, &segment_context);
        cache_bytes                   = add_bytes(cache_bytes, cache_.pending_bytes(segment_graph));
        ggml_free(segment_context);
        size_t stand_in_bytes = 0;
        for (const auto& input : segment.input_refs) {
            const ggml_tensor* tensor = ggml_graph_cut::input_tensor(graph, input);
            if (stand_ins_.count(tensor) != 0) {
                stand_in_bytes = add_bytes(stand_in_bytes, ggml_nbytes(tensor));
            }
        }
        size_t weight_bytes = tensor_bytes(ggml_graph_cut::param_tensors(graph, segment));
        if (index + 1 < plan.segments.size()) {
            weight_bytes = add_bytes(weight_bytes, tensor_bytes(ggml_graph_cut::param_tensors(graph, plan.segments[index + 1])));
        }
        peak_bytes = std::max(peak_bytes, held_bytes(compute_bytes_without(stand_in_bytes, segment.compute_buffer_size),
                                                     weight_bytes, cut_bytes[index], cache_bytes));
    }
    return peak_bytes;
}

GGMLRunner::Forecast GGMLRunner::foresee(get_graph_cb_t get_graph, StandIn stand_in) {
    Forecast forecast;
    if (graph_active_ || !runner_start()) {
        return forecast;
    }
    graph_active_ = true;
    stand_in_     = std::move(stand_in);
    struct ForeseeEndGuard {
        GGMLRunner& runner;
        ~ForeseeEndGuard() {
            runner.cache_.graph_end(false);
            runner.free_compute_ctx();
            runner.stand_in_ = nullptr;
            runner.stand_ins_.clear();
            runner.graph_active_ = false;
        }
    } end_guard{*this};
    ggml_cgraph* graph = nullptr;
    if (!prepare_compute_graph(get_graph, &graph)) {
        return forecast;
    }
    collect_graph_params(graph);
    // A graph with stand-ins is planned apart: its plan's compute buffers hold them, the real graph's do not.
    ggml_graph_cut::PlanCache own_plans;
    const auto& plan = stand_ins_.empty()
                           ? resolve_graph_cut_plan(graph)
                           : ggml_graph_cut::resolve_plan(runtime_backend, graph, &own_plans, params_tensor_set_, get_desc().c_str());
    if (!plan.valid) {
        return forecast;
    }
    size_t stand_in_bytes = 0;
    for (const ggml_tensor* tensor : stand_ins_) {
        stand_in_bytes = add_bytes(stand_in_bytes, ggml_nbytes(tensor));
    }
    const size_t cache_bytes = add_bytes(cache_.resident_bytes(ggml_backend_get_device(runtime_backend)), stand_in_bytes);
    forecast.planned         = true;
    forecast.peak_bytes      = can_run_segmented(plan)
                                   ? segmented_peak_bytes(graph, plan, cache_bytes)
                                   : held_bytes(compute_bytes_without(stand_in_bytes, plan.compute_buffer_size),
                                                tensor_bytes(collect_used_param_tensors(graph)), 0,
                                                add_bytes(cache_bytes, cache_.pending_bytes(graph)));
    return forecast;
}

size_t GGMLRunner::graph_capacity_bytes() const {
    size_t capacity = max_graph_vram_bytes > 0 ? max_graph_vram_bytes : SIZE_MAX;
    if (auto manager = residency_manager.lock()) {
        capacity = std::min(capacity, manager->compute_backend_device_capacity(runtime_backend));
    }
    return capacity == SIZE_MAX || capacity <= PLANNING_HEADROOM ? 0 : capacity - PLANNING_HEADROOM;
}

bool GGMLRunner::execute_segment(ggml_cgraph* graph, int n_threads) {
    if (sd_backend_is_cpu(runtime_backend)) {
        sd_backend_cpu_set_n_threads(runtime_backend, n_threads);
    }
    if (workspace_.cpu_backend() != nullptr) {
        sd_backend_cpu_set_n_threads(workspace_.cpu_backend(), n_threads);
    }
    auto scheduler = workspace_.scheduler();
    ggml_status status;
    if (scheduler != nullptr) {
        if (sd_get_backend_eval_callback() != nullptr && !multi_device_eval_callback_warned) {
            LOG_WARN("%s: eval callback is not supported with the backend scheduler; ignoring", get_desc().c_str());
            multi_device_eval_callback_warned = true;
        }
        status = ggml_backend_sched_graph_compute(scheduler, graph);
    } else {
        status = sd_backend_graph_compute_with_eval_callback(runtime_backend, graph,
                                                             sd_get_backend_eval_callback(),
                                                             sd_get_backend_eval_callback_data());
    }
    workspace_.synchronize();
    if (status != GGML_STATUS_SUCCESS) {
        last_compute_status_ = status;
        LOG_ERROR("%s compute failed: %s", get_desc().c_str(), ggml_status_to_string(status));
        return false;
    }
    const std::string description = get_desc();
    if (!debug_tensors.empty()) {
        std::unordered_set<const ggml_tensor*> graph_tensors;
        const int leaf_count = ggml_graph_cut::leaf_count(graph);
        const int node_count = ggml_graph_n_nodes(graph);
        graph_tensors.reserve(static_cast<size_t>(leaf_count + node_count));
        for (int index = 0; index < leaf_count; ++index) {
            graph_tensors.insert(ggml_graph_cut::leaf_tensor(graph, index));
        }
        for (int index = 0; index < node_count; ++index) {
            graph_tensors.insert(ggml_graph_node(graph, index));
        }

        for (const auto& entry : debug_tensors) {
            ggml_tensor* tensor = entry.first;
            if (tensor == nullptr || graph_tensors.find(tensor) == graph_tensors.end()) {
                continue;
            }
            ggml_backend_buffer_t buffer =
                tensor->view_src != nullptr ? tensor->view_src->buffer : tensor->buffer;
            if (buffer == nullptr) {
                LOG_WARN("%s skip debug tensor '%s': tensor buffer not set",
                         description.c_str(),
                         entry.second.c_str());
                continue;
            }
            if (tensor->type != GGML_TYPE_F32) {
                LOG_WARN("%s skip debug tensor '%s': only GGML_TYPE_F32 is supported, got %s",
                         description.c_str(),
                         entry.second.c_str(),
                         ggml_type_name(tensor->type));
                continue;
            }
            auto debug_tensor = make_sd_tensor_from_ggml<float>(tensor);
            print_sd_tensor(debug_tensor, false, entry.second.c_str());
        }
    }

    return true;
}

void GGMLRunner::activate_prefetched_for(const std::vector<ggml_tensor*>& params) {
    if (prefetched_params_.empty()) {
        return;
    }
    const std::unordered_set<const ggml_tensor*> ahead(prefetched_params_.begin(), prefetched_params_.end());
    if (std::none_of(params.begin(), params.end(), [&](const ggml_tensor* t) { return ahead.count(t) != 0; })) {
        return;  // another graph (the copy keeps running beside it)
    }
    auto manager = residency_manager.lock();
    if (manager != nullptr && !manager->activate_prefetched_params(reinterpret_cast<uintptr_t>(this), prefetched_params_)) {
        manager->clear_prefetched_params(reinterpret_cast<uintptr_t>(this));  // staged the usual way below
    }
    prefetched_params_.clear();
}

bool GGMLRunner::drop_pending_prefetch() {
    if (prefetched_params_.empty()) {
        return false;
    }
    prefetched_params_.clear();
    if (auto manager = residency_manager.lock()) {
        manager->clear_prefetched_params(reinterpret_cast<uintptr_t>(this));
    }
    return true;
}

bool GGMLRunner::prefetch_graph_kind(const char* kind, size_t headroom_bytes) {
    auto manager = residency_manager.lock();
    auto found   = kind_params_.find(kind != nullptr ? kind : "");
    if (manager == nullptr || !manager->prefetch_enabled() || found == kind_params_.end() || found->second.empty() ||
        !prefetched_params_.empty() || runtime_backend == nullptr || sd_backend_is_cpu(runtime_backend) ||
        is_multi_device()) {
        return false;
    }
    rebuild_params_tensor_set();
    for (ggml_tensor* tensor : found->second) {
        if (params_tensor_set_.count(tensor) == 0) {  // the params were made again since
            kind_params_.erase(found);
            return false;
        }
    }
    // The budget every graph of this runner obeys (memory_requests): once scheduled, the copy counts as resident and
    // cannot be evicted, so a copy outside the budget would leave this runner's next graphs short.
    DeviceMemoryRequest request;
    request.compute_backend          = runtime_backend;
    request.owner_id                 = reinterpret_cast<uintptr_t>(this);
    request.pending_allocation_bytes = headroom_bytes;
    request.runtime_resident_bytes   = retained_runtime_buffer_bytes(runtime_backend);
    request.max_backend_bytes        = max_graph_vram_bytes;
    std::vector<ggml_tensor*> keep   = found->second;
    for (const auto& entry : kind_params_) {
        keep.insert(keep.end(), entry.second.begin(), entry.second.end());
    }
    if (!manager->make_room_for_prefetch(request, found->second, keep)) {
        LOG_DEBUG("%s not copying the weights of its next %s graph ahead: no room for them with %.2f MB kept free",
                  get_desc().c_str(), kind, headroom_bytes / (1024.0 * 1024.0));
        return false;
    }
    if (manager->prefetch_params(reinterpret_cast<uintptr_t>(this), found->second) != WeightPrefetchResult::Scheduled) {
        manager->clear_prefetched_params(reinterpret_cast<uintptr_t>(this));
        return false;
    }
    prefetched_params_ = found->second;
    LOG_DEBUG("%s copying the weights of its next %s graph ahead (%zu tensors)", get_desc().c_str(), kind, prefetched_params_.size());
    return true;
}

std::optional<Tensor<float>> GGMLRunner::execute_graph(ggml_cgraph* graph, int n_threads, bool no_return, const std::function<bool()>& read_outputs) {
    if (!assign_graph_cut_layer_split_backends(graph)) {
        return std::nullopt;
    }
    const auto params           = collect_used_param_tensors(graph);
    if (!graph_kind_.empty()) {
        kind_params_[graph_kind_] = params;
    }
    activate_prefetched_for(params);
    const auto& cached_plan     = resolve_graph_cut_plan(graph);
    const auto full_measurement = measure(graph, cached_plan.compute_buffer_size);
    if (full_measurement.buffers.empty()) {
        last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
        return std::nullopt;
    }
    auto check_monolithic = [&]() {
        auto requests = memory_requests(full_measurement.buffers, cache_.pending_bytes(graph), new_scratch_bytes(graph));
        for (auto& request : requests) {
            request.pending_allocation_bytes = add_bytes(request.pending_allocation_bytes, PLANNING_HEADROOM);
        }
        if (auto keeper = residency_manager.lock(); keeper != nullptr && keeper->keeps_staged_params()) {
            // other runners' weights kept idle on the card are evicted before this graph is cut into segments
            for (const auto& request : requests) {
                if (!keeper->ensure_compute_backend_capacity(request, params, {}, params)) {
                    return false;
                }
            }
            return true;
        }
        return fits(requests, params);
    };
    // A copy ahead for a later graph (prefetch_graph_kind) gives way to the graph that runs now.
    auto fits_monolithic = [&]() { return check_monolithic() || (drop_pending_prefetch() && check_monolithic()); };
    // The one ladder of a graph the device may not hold: in one piece where that is expected to fit, else in its cut
    // segments. The one-piece choice is a forecast: where the run it chose fails for memory before any of the graph
    // has executed, the graph runs in its segments after all. A failure for memory that leaves this function is the
    // caller's to answer with a smaller graph.
    const bool segmentable = can_run_segmented(cached_plan);
    bool executed          = false;
    if (!segmentable || fits_monolithic()) {
        auto output = execute_plan(graph, cached_plan, false, full_measurement, n_threads, no_return, read_outputs, executed);
        if (output.has_value() || !segmentable || executed || last_compute_status_ != GGML_STATUS_ALLOC_FAILED) {
            return output;
        }
        LOG_WARN("%s does not fit in one piece after all; running it in segments", get_desc().c_str());
    }
    return execute_plan(graph, cached_plan, true, full_measurement, n_threads, no_return, read_outputs, executed);
}

std::optional<Tensor<float>> GGMLRunner::execute_plan(ggml_cgraph* graph,
                                                      const GraphCutPlan& cached_plan,
                                                      bool segmented,
                                                      const ComputeWorkspace::Measurement& full_measurement,
                                                      int n_threads,
                                                      bool no_return,
                                                      const std::function<bool()>& read_outputs,
                                                      bool& executed) {
    auto manager = residency_manager.lock();
    ggml_graph_cut::Plan monolithic_plan;
    if (!segmented) {
        monolithic_plan.segments.emplace_back();
        auto& segment               = monolithic_plan.segments.back();
        segment.group_name          = "graph";
        segment.compute_buffer_size = cached_plan.compute_buffer_size;
        segment.internal_node_indices.reserve(ggml_graph_n_nodes(graph));
        segment.input_refs.reserve(ggml_graph_cut::leaf_count(graph));
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            segment.internal_node_indices.push_back(i);
        }
        for (int i = 0; i < ggml_graph_cut::leaf_count(graph); ++i) {
            auto tensor = ggml_graph_cut::leaf_tensor(graph, i);
            ggml_graph_cut::Segment::InputRef input;
            input.leaf_index = i;
            input.type       = canonical_param_tensor(tensor) != nullptr
                                   ? ggml_graph_cut::Segment::INPUT_PARAM
                                   : ggml_graph_cut::Segment::INPUT_EXTERNAL;
            segment.input_refs.push_back(input);
        }
    }
    const auto& plan            = segmented ? cached_plan : monolithic_plan;
    const bool segments_changed = plan.segments.size() != logged_segment_count_;
    if (segments_changed && (segmented || logged_segment_count_ > 1)) {
        LOG_VERBOSE("%s using %zu segment%s", get_desc().c_str(),
                    plan.segments.size(), plan.segments.size() == 1 ? "" : "s");
    }
    SegmentGraphBindings bindings(cut_cache_, plan, graph);
    SegmentWeightPipeline weights(manager, runtime_backend, reinterpret_cast<uintptr_t>(this),
                                  graph, plan, params_tensor_set_,
                                  segmented && manager != nullptr && manager->prefetch_enabled());

    std::map<ggml_backend_t, size_t> peak_compute_bytes;
    auto track_compute_buffer = [&](ggml_backend_t backend) {
        if (backend != nullptr) {
            auto& peak = peak_compute_bytes[backend];
            peak       = std::max(peak, workspace_.bytes(backend));
        }
    };
    // SD_SEGMENT_TIMES=1: one line per graph run with where its host time went (developers' timeline; 2: per segment).
    static const int segment_times = [] {
        const char* value = std::getenv("SD_SEGMENT_TIMES");
        return value != nullptr ? std::atoi(value) : 0;
    }();
    int64_t t_graph = ggml_time_us(), t_iter_end = t_graph;
    int64_t us_setup = 0, us_copy = 0, us_compute = 0, us_capture = 0, us_between = 0;
    std::optional<Tensor<float>> output = Tensor<float>();
    for (size_t index = 0; index < plan.segments.size(); ++index) {
        const int64_t t_iter = ggml_time_us();
        us_between += t_iter - t_iter_end;
        int64_t t_copy0 = t_iter, t_copy1 = t_iter, t_exec1 = t_iter;
        const auto& segment = plan.segments[index];
        const bool last     = index + 1 == plan.segments.size();
        auto fail_segment   = [&](const char* phase) {
            LOG_ERROR("%s segment %zu/%zu (%s) failed during %s", get_desc().c_str(),
                        index + 1, plan.segments.size(), segment.group_name.c_str(), phase);
            return std::nullopt;
        };
        cut_cache_.prune(segment.live_cut_names);
        bindings.reset(segment);
        if (!bindings.bind_cached_inputs(segment, get_desc().c_str())) {
            return fail_segment("input binding");
        }
        ggml_context* segment_context = nullptr;
        auto segment_graph            = segmented
                                            ? ggml_graph_cut::build_segment_graph(graph, segment, &segment_context)
                                            : graph;
        struct SegmentCleanup {
            GGMLRunner& runner;
            SegmentWeightPipeline& weights;
            SegmentGraphBindings& bindings;
            ggml_context* context;
            ~SegmentCleanup() {
                if (!runner.workspace_.segment_end()) {
                    runner.last_compute_status_ = GGML_STATUS_FAILED;
                }
                bindings.restore();
                weights.segment_end();
                ggml_free(context);
                runner.sync_runtime_residency();
            }
        } segment_cleanup{*this, weights, bindings, segment_context};

        auto measurement = segmented ? measure(segment_graph, segment.compute_buffer_size) : full_measurement;
        if (!workspace_.prepare(measurement)) {
            last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
            return fail_segment("workspace preparation");
        }
        const size_t cut_bytes       = last ? 0 : cut_cache_.estimate_output_bytes(graph, segment);
        const size_t new_cache_bytes = add_bytes(cut_bytes, cache_.pending_bytes(segment_graph));
        const size_t scratch_bytes   = new_scratch_bytes(segment_graph);
        auto ensure_capacity         = [&]() {
            sync_runtime_residency();
            auto requests = memory_requests(measurement.buffers, new_cache_bytes, scratch_bytes);
            if (fits(requests, weights.params(index))) {
                return true;
            }
            if (workspace_.release_excess(measurement)) {
                sync_runtime_residency();
                requests = memory_requests(measurement.buffers, new_cache_bytes, scratch_bytes);
            }
            bool ready = weights.ensure_segment_capacity(index, requests);
            if (!ready && drop_pending_prefetch()) {
                sync_runtime_residency();
                requests = memory_requests(measurement.buffers, new_cache_bytes, scratch_bytes);
                ready    = weights.ensure_segment_capacity(index, requests);
            }
            if (!ready && manager != nullptr) {
                last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
            }
            return ready;
        };
        if (!weights.segment_start(index, ensure_capacity)) {
            return fail_segment("weight preparation");
        }
        // Preparing weights can execute LoRA graphs and reclaim an idle workspace.
        if (!workspace_.measurement_matches(segment_graph, measurement)) {
            measurement = measure(segment_graph, segment.compute_buffer_size);
        }
        if (!workspace_.prepare(measurement)) {
            last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
            return fail_segment("workspace preparation");
        }
        if (!ensure_capacity()) {
            return fail_segment("workspace capacity check");
        }
        if (!workspace_.allocate(segment_graph, [&](ggml_backend_sched_t scheduler, ggml_cgraph* current) {
                pin_multi_device_nodes(scheduler, current);
            })) {
            last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
            return fail_segment("workspace allocation");
        }
        for (const auto& size : measurement.buffers) {
            track_compute_buffer(size.backend);
        }
        if (workspace_.scheduler() != nullptr) {
            track_compute_buffer(workspace_.cpu_backend());
        }
        if (!ensure_capacity()) {
            return fail_segment("allocated capacity check");
        }
        copy_data_to_backend_tensor(segment_graph, false);
        t_copy0                = ggml_time_us();
        auto prefetch_requests = memory_requests(measurement.buffers, new_cache_bytes, scratch_bytes);
        if (!prefetch_requests.empty()) {
            weights.enqueue_next(index, prefetch_requests.front());
        }
        t_copy1 = ggml_time_us();
        LOG_DEBUG("%s executing segment %zu/%zu: %s", get_desc().c_str(),
                  index + 1, plan.segments.size(), segment.group_name.c_str());
        executed = true;
        if (!execute_segment(segment_graph, n_threads)) {
            return fail_segment("execution");
        }
        t_exec1 = ggml_time_us();
        if (manager != nullptr) {
            manager->note_compute_backend_scratch(runtime_backend, sd_backend_graph_scratch_bytes(runtime_backend, segment_graph));
        }
        auto cache_status = cache_.capture(segment_graph);
        if (cache_status == GGML_STATUS_SUCCESS) {
            cache_status = cut_cache_.capture(graph, segment, get_desc().c_str());
        }
        if (cache_status != GGML_STATUS_SUCCESS) {
            last_compute_status_ = cache_status;
            return fail_segment("output caching");
        }
        sync_runtime_residency();
        if (last) {
            if (read_outputs && !read_outputs()) {
                return fail_segment("output finalization");
            }
            if (!no_return) {
                auto result = ggml_get_tensor(compute_ctx, final_result_name.c_str());
                output      = read_graph_tensor(result, "output");
                if (!output.has_value()) {
                    return fail_segment("output readback");
                }
            }
        }
        if (!workspace_.segment_end()) {
            last_compute_status_ = GGML_STATUS_FAILED;
            return fail_segment("workspace synchronization");
        }
        // Final outputs and their callbacks may still be views of consumed cuts.
        cut_cache_.prune(segment.future_cut_names);
        t_iter_end = ggml_time_us();
        us_setup += t_copy0 - t_iter;
        us_copy += t_copy1 - t_copy0;
        us_compute += t_exec1 - t_copy1;
        us_capture += t_iter_end - t_exec1;
        if (segment_times >= 2) {
            LOG_INFO("%s segment %zu/%zu %s: setup %.2f copy-ahead %.2f compute %.2f capture %.2f ms",
                     get_desc().c_str(), index + 1, plan.segments.size(), segment.group_name.c_str(),
                     (t_copy0 - t_iter) / 1e3, (t_copy1 - t_copy0) / 1e3, (t_exec1 - t_copy1) / 1e3,
                     (t_iter_end - t_exec1) / 1e3);
        }
    }
    if (segment_times >= 1) {
        const int64_t t_end = ggml_time_us();
        LOG_INFO("%s graph run: %zu segment%s, %.1f ms = setup %.1f + copy-ahead %.1f + compute %.1f + capture %.1f "
                 "+ between %.1f + tail %.1f",
                 get_desc().c_str(), plan.segments.size(), plan.segments.size() == 1 ? "" : "s",
                 (t_end - t_graph) / 1e3, us_setup / 1e3, us_copy / 1e3, us_compute / 1e3, us_capture / 1e3,
                 us_between / 1e3, (t_end - t_iter_end) / 1e3);
    }
    if (segments_changed || peak_compute_bytes != logged_compute_bytes_) {
        for (const auto& entry : peak_compute_bytes) {
            LOG_VERBOSE("%s compute buffer size: %.2f MB(%s) on %s (peak across %zu segment%s)",
                        get_desc().c_str(), entry.second / (1024.0 * 1024.0),
                        sd_backend_is_cpu(entry.first) ? "RAM" : "VRAM", ggml_backend_name(entry.first),
                        plan.segments.size(), plan.segments.size() == 1 ? "" : "s");
        }
        logged_compute_bytes_ = std::move(peak_compute_bytes);
        logged_segment_count_ = plan.segments.size();
    }
    return output;
}
