#ifndef __SD_CORE_GGML_RUNNER_H__
#define __SD_CORE_GGML_RUNNER_H__

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/compute_workspace.h"
#include "core/ggml_graph_cut.h"
#include "core/runner_cache.h"
#include "core/tensor_ggml.hpp"
#include "core/util.h"
#include "device_residency_manager.h"

/* SDXL with LoRA requires more space */
#define MAX_PARAMS_TENSOR_NUM 32768
#define MAX_GRAPH_SIZE 327680

struct WeightAdapter {
    struct ForwardParams {
        enum class op_type_t {
            OP_LINEAR,
            OP_CONV2D,
        } op_type;
        struct {
            bool force_prec_f32 = false;
            float scale         = 1.f;
        } linear;
        struct conv2d_params_t {
            int s0          = 1;
            int s1          = 1;
            int p0          = 0;
            int p1          = 0;
            int d0          = 1;
            int d1          = 1;
            bool direct     = false;
            bool circular_x = false;
            bool circular_y = false;
            float scale     = 1.f;
        } conv2d;
    };
    virtual ggml_tensor* patch_weight(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* weight, const std::string& weight_name) = 0;
    virtual ggml_tensor* forward_with_lora(ggml_context* ctx,
                                           ggml_backend_t backend,
                                           ggml_tensor* x,
                                           ggml_tensor* w,
                                           ggml_tensor* b,
                                           const std::string& prefix,
                                           ForwardParams forward_params)                                                              = 0;
    virtual ggml_tensor* add_lora_to_output(ggml_context* ctx,
                                            ggml_backend_t backend,
                                            ggml_tensor* x,
                                            ggml_tensor* w,
                                            ggml_tensor* output,
                                            const std::string& prefix,
                                            ForwardParams forward_params)                                                             = 0;
    virtual size_t get_extra_graph_size()                                                                                             = 0;
};

struct GGMLRunnerContext {
    ggml_backend_t backend                                           = nullptr;
    ggml_context* ggml_ctx                                           = nullptr;
    ggml_cgraph* graph                                               = nullptr;
    bool flash_attn_enabled                                          = false;
    bool sage_attn_enabled                                           = false;
    float linear_scale                                               = 0.f;
    float attn_scale                                                 = 0.f;
    bool conv2d_direct_enabled                                       = false;
    bool conv3d_direct_enabled                                       = false;
    bool circular_x_enabled                                          = false;
    bool circular_y_enabled                                          = false;
    ggml_tensor* ip_context                                          = nullptr;
    float ip_scale                                                   = 1.0f;
    std::shared_ptr<WeightAdapter> weight_adapter                    = nullptr;
    std::vector<std::pair<ggml_tensor*, std::string>>* debug_tensors = nullptr;
    std::function<ggml_tensor*(const std::string&)> get_cache_tensor;
    std::function<void(const std::string&, ggml_tensor*)> cache_tensor;
    std::function<void(ggml_tensor*, const void*)> set_backend_tensor_data;
    std::map<std::pair<ggml_tensor*, int>, ggml_tensor*> int8_convrot_cache;

    void capture_tensor(const std::string& name, ggml_tensor* tensor) {
        if (debug_tensors == nullptr || tensor == nullptr) {
            return;
        }
        ggml_tensor* snapshot = ggml_cont(ggml_ctx, tensor);
        ggml_tensor* dst      = ggml_dup_tensor(ggml_ctx, snapshot);
        snapshot              = ggml_cpy(ggml_ctx, snapshot, dst);
        ggml_set_output(snapshot);
        debug_tensors->push_back({snapshot, name});
    }

    ggml_tensor* load_cache_tensor(const std::string& name) const {
        if (!get_cache_tensor) {
            return nullptr;
        }
        return get_cache_tensor(name);
    }

    void expand_graph(ggml_tensor* tensor) const {
        if (graph != nullptr && tensor != nullptr) {
            ggml_build_forward_expand(graph, tensor);
        }
    }

    // Keeps `tensor` allocated until the nodes added to the graph so far have run: appends a no-op node (op NONE, a
    // view of `tensor` reading it, like ggml_backend_sched's allocation dependencies) that the graph allocator counts
    // as a use of it and that the backends skip. For a backend that fuses a later node with ops reading `tensor`.
    void keep_allocated(ggml_tensor* tensor) const {
        if (graph != nullptr && tensor != nullptr) {
            ggml_tensor* dep = ggml_view_tensor(ggml_ctx, tensor);
            dep->src[0]      = tensor;
            ggml_graph_add_node(graph, dep);
        }
    }

    void persist_cache_tensor(const std::string& name, ggml_tensor* tensor) const {
        if (!cache_tensor || tensor == nullptr) {
            return;
        }
        cache_tensor(name, tensor);
    }

    void bind_backend_tensor_data(ggml_tensor* tensor, const void* data) const {
        if (!set_backend_tensor_data || tensor == nullptr || data == nullptr) {
            return;
        }
        set_backend_tensor_data(tensor, data);
    }
};

ggml_tensor* ggml_ext_attention_ext(GGMLRunnerContext* ctx,
                                    ggml_tensor* q,
                                    ggml_tensor* k,
                                    ggml_tensor* v,
                                    int64_t n_head,
                                    ggml_tensor* mask     = nullptr,
                                    bool skip_reshape     = false,
                                    bool flash_attn       = false,
                                    float kv_scale        = 1.f,
                                    bool* used_flash_attn = nullptr,
                                    bool strided_f32_v    = false);

struct GGMLRunner {
private:
    std::map<ggml_backend_t, size_t> logged_compute_bytes_;
    size_t logged_segment_count_     = 0;
    ggml_status last_compute_status_ = GGML_STATUS_SUCCESS;
    int retained_cache_offers_       = 0;
    bool retained_cache_reclaimer_   = false;

    sd::ComputeWorkspace::Measurement measure(ggml_cgraph* graph, size_t direct_bytes);
    // What a graph adds on the runtime device beside its buffers: its cut outputs (cut_bytes), its new cache entries
    // and the part of its backend scratch the backend does not keep yet.
    size_t added_runtime_bytes(ggml_cgraph* graph, size_t cut_bytes) const;
    std::vector<DeviceMemoryRequest> memory_requests(const std::vector<sd::BackendBufferSize>& sizes,
                                                     size_t added_bytes) const;
    bool fits(const std::vector<DeviceMemoryRequest>& requests,
              const std::vector<ggml_tensor*>& params) const;
    bool execute_segment(ggml_cgraph* graph, int n_threads);
    void collect_graph_params(ggml_cgraph* graph);
    void update_retained_cache_reclaimer();
    // Graph kinds (set_graph_kind): the weights the last graph of each kind took, and the weights copied ahead for
    // one kind (prefetch_graph_kind) that the next graph taking any of them activates.
    std::string graph_kind_;
    std::map<std::string, std::vector<ggml_tensor*>> kind_params_;
    std::vector<ggml_tensor*> prefetched_params_;
    void activate_prefetched_for(const std::vector<ggml_tensor*>& params);
    // A copy ahead still waiting for its graph freed (a graph of this runner short of memory, or the run's end).
    // -> whether there was one.
    bool drop_pending_prefetch();
    // Whether a graph with this cut plan may run in its segments here. execute_graph and foresee both ask: a graph
    // is foreseen the way it would run.
    bool can_run_segmented(const sd::ggml_graph_cut::Plan& plan) const;
    // How a graph is run is decided here alone: in one piece, or in the segments of its cut plan.
    std::optional<sd::Tensor<float>> execute_graph(ggml_cgraph* graph, int n_threads, bool no_return, const std::function<bool()>& read_outputs);
    // One run of the graph, in one piece or segmented. executed: whether any of the graph was given to the backend.
    std::optional<sd::Tensor<float>> execute_plan(ggml_cgraph* graph,
                                                  const sd::ggml_graph_cut::Plan& cached_plan,
                                                  bool segmented,
                                                  const sd::ComputeWorkspace::Measurement& full_measurement,
                                                  int n_threads,
                                                  bool no_return,
                                                  const std::function<bool()>& read_outputs,
                                                  bool& executed);

protected:
    typedef std::function<ggml_cgraph*()> get_graph_cb_t;
    using GraphCutPlan = sd::ggml_graph_cut::Plan;

    ggml_backend_t runtime_backend = nullptr;

    ggml_context* params_ctx = nullptr;

    sd::RunnerCache cache_;
    sd::GraphCutTensorCache cut_cache_;
    sd::ComputeWorkspace workspace_;
    ggml_context* compute_ctx = nullptr;
    bool runner_started_      = false;
    bool graph_active_        = false;

    size_t max_graph_vram_bytes        = 0;
    bool graph_cut_layer_split_enabled = false;
    std::vector<size_t> graph_cut_layer_split_backend_vram_limits_;

    std::vector<ggml_backend_t> extra_runtime_backends;  // borrowed (SDBackendManager-owned)
    bool multi_device_eval_callback_warned = false;

    std::shared_ptr<WeightAdapter> weight_adapter = nullptr;
    std::weak_ptr<DeviceResidencyManager> residency_manager;
    bool params_tensor_set_dirty_ = true;

    std::vector<float> one_vec = {1.f};
    ggml_tensor* one_tensor    = nullptr;

    std::vector<int> zero_int_vec = {0};
    ggml_tensor* zero_int_tensor  = nullptr;

    std::map<ggml_tensor*, const void*> backend_tensor_data_map;
    std::vector<std::pair<ggml_tensor*, std::string>> debug_tensors;
    const std::string final_result_name = "ggml_runner_final_result_tensor";

    bool flash_attn_enabled    = false;
    bool sage_attn_enabled     = false;
    float linear_scale         = 0.f;
    float attn_scale           = 0.f;
    bool conv2d_direct_enabled = false;
    bool conv3d_direct_enabled = false;
    bool circular_x_enabled    = false;
    bool circular_y_enabled    = false;

    sd::ggml_graph_cut::PlanCache graph_cut_plan_cache_;
    std::unordered_set<const ggml_tensor*> params_tensor_set_;
    std::unordered_map<const ggml_tensor*, ggml_backend_t> graph_cut_layer_split_assignments_;
    std::unordered_map<const ggml_tensor*, ggml_backend_t> graph_cut_layer_split_node_assignments_;
    bool graph_cut_layer_split_primary_notice_logged_ = false;

    template <typename T>
    static sd::Tensor<T> take_or_empty(std::optional<sd::Tensor<T>> tensor) {
        if (!tensor.has_value()) {
            return {};
        }
        return std::move(*tensor);
    }

    template <typename T>
    static sd::Tensor<T> restore_trailing_singleton_dims(std::optional<sd::Tensor<T>> tensor,
                                                         size_t expected_dim) {
        return restore_trailing_singleton_dims(take_or_empty(std::move(tensor)), expected_dim);
    }

    template <typename T>
    static sd::Tensor<T> restore_trailing_singleton_dims(sd::Tensor<T> tensor,
                                                         size_t expected_dim) {
        if (tensor.empty()) {
            return tensor;
        }
        while (static_cast<size_t>(tensor.dim()) < expected_dim) {
            tensor.unsqueeze_(tensor.dim());
        }
        return tensor;
    }

    void alloc_params_ctx();

    void free_params_ctx();

    void alloc_compute_ctx();

    void free_compute_ctx();

    void rebuild_params_tensor_set();

    ggml_tensor* canonical_param_tensor(ggml_tensor* tensor);

    std::vector<ggml_tensor*> collect_used_param_tensors(ggml_cgraph* gf);

    void evict_compute_backend_param_tensors(const std::vector<ggml_tensor*>& tensors);

    void prepare_build_in_tensor_before();

    void prepare_build_in_tensor_after(ggml_cgraph* gf);

    ggml_cgraph* new_graph_custom(size_t graph_size);

    ggml_cgraph* get_compute_graph(get_graph_cb_t get_graph);

    bool prepare_compute_graph(get_graph_cb_t get_graph,
                               ggml_cgraph** gf_out);

    ggml_backend_t backend_for_weight(const ggml_tensor* tensor) const;

    // Weightless ops have no scheduler anchor, so pin them to the most recent
    // weight device. Views must stay unpinned or cross-device copies can be
    // skipped for their consumers.
    void pin_multi_device_nodes(ggml_backend_sched_t sched, ggml_cgraph* gf, ggml_cgraph* original_graph = nullptr);

    bool is_multi_device() const {
        return !extra_runtime_backends.empty();
    }

    size_t reusable_compute_buffer_bytes() const {
        return workspace_.bytes(runtime_backend);
    }

    size_t retained_runtime_buffer_bytes(ggml_backend_t backend = nullptr) const;

    void sync_runtime_residency();

    // Cache entries kept from one run (runner_start .. runner_end) to the next, e.g. a prompt's prefix that the next
    // picture with the same inputs reuses. Between runs they stay on the device as this runner's runtime residency;
    // free_cache_ctx_and_buffer() drops them, and so does the residency manager while they are offered
    // (offer_retained_cache).
    virtual bool retain_cache_entry(const std::string& name) const { return false; }

    std::optional<sd::Tensor<float>> read_graph_tensor(ggml_tensor* tensor, const char* label);

    void copy_data_to_backend_tensor(ggml_cgraph* gf, bool clear_after_copy = true);

    const GraphCutPlan& resolve_graph_cut_plan(ggml_cgraph* gf);

    const GraphCutPlan& resolve_graph_cut_layer_split_plan(ggml_cgraph* gf);

    bool assign_graph_cut_layer_split_backends(ggml_cgraph* gf);

public:
    bool runner_start();

    bool runner_started() const { return runner_started_; }

    void runner_end();

    // While this runner is idle, lets the residency manager drop the cache entries it retains (retain_cache_entry)
    // when another runner cannot fit next to them. Nested offers are counted; offer_retained_cache(false) withdraws
    // one. Only for the span of another runner's work: the manager takes any registered reclaimer for an execution
    // in progress and refuses LoRA and model source changes meanwhile.
    void offer_retained_cache(bool offered);

public:
    virtual std::string get_desc() = 0;

    GGMLRunner(ggml_backend_t backend,
               std::shared_ptr<DeviceResidencyManager> manager = nullptr);

    virtual ~GGMLRunner();

    // Binding a graph schedules cache outputs at registration instead of graph end.
    virtual GGMLRunnerContext get_context(ggml_cgraph* graph = nullptr);

    void reset_compute_ctx();

public:
    void free_cache_ctx_and_buffer();

    // do copy after alloc graph
    void set_backend_tensor_data(ggml_tensor* tensor, const void* data);

    template <typename T>
    ggml_tensor* make_input(const sd::Tensor<T>& tensor) {
        ggml_tensor* input = sd::make_ggml_tensor(compute_ctx, tensor, false);
        set_backend_tensor_data(input, tensor.data());
        return input;
    }

    template <typename T>
    ggml_tensor* make_optional_input(const sd::Tensor<T>& tensor) {
        if (tensor.empty()) {
            return nullptr;
        }
        return make_input(tensor);
    }

    template <typename T>
    ggml_tensor* make_optional_input(const sd::Tensor<T>* tensor) {
        if (tensor == nullptr) {
            return nullptr;
        }
        return make_input(*tensor);
    }

    ggml_tensor* to_backend(ggml_tensor* tensor);

    void cache(const std::string name, ggml_tensor* tensor, ggml_cgraph* graph = nullptr);

    ggml_tensor* get_cache_tensor_by_name(const std::string& name) {
        bool unparked       = false;
        ggml_tensor* tensor = cache_.get(name, &unparked);
        if (unparked) {
            sync_runtime_residency();  // back on the device (SD_PARK_RETAINED_CACHE): the capacity checks count it again
        }
        return tensor;
    }

    std::optional<sd::Tensor<float>> compute(get_graph_cb_t get_graph,
                                             int n_threads,
                                             bool auto_runner_end                      = true,
                                             bool no_return                            = false,
                                             const std::function<bool()>& read_outputs = {});

    // GGML_STATUS_ALLOC_FAILED: the last compute()'s graph does not fit on the device, in one piece or in its
    // segments; the caller can only draw a smaller graph.
    ggml_status last_compute_status() const { return last_compute_status_; }

    // The most a graph would hold on the runtime device at once, foreseen from its cut plan without running it, the
    // way it runs where it does not fit in one piece: segmented where this runner can, else whole. A segment holds
    // its compute buffer, its weights and the next segment's (copied ahead), the graph-cut tensors of that moment,
    // and the cache entries kept once it has run: those held before the graph, and those the graph persists up to
    // and including that segment.
    struct Forecast {
        bool planned      = false;  // false: the graph could not be built or planned
        size_t peak_bytes = 0;
        bool fits(size_t capacity_bytes) const { return planned && peak_bytes <= capacity_bytes; }
        bool exceeds(size_t capacity_bytes) const { return planned && peak_bytes > capacity_bytes; }
    };

    // A tensor of the shape and type a cache entry will have (nullptr: the name is not one), for a graph foreseen
    // before the entries it reads exist. Stand-ins count as cache entries held.
    using StandIn = std::function<ggml_tensor*(ggml_context*, const std::string&)>;

    Forecast foresee(get_graph_cb_t get_graph, StandIn stand_in = {});

    // The most a graph of this runner could hold on its runtime device: its budget (max_graph_vram_bytes), or less
    // where the device itself has less, everything the residency manager tracks there freed; less the planning
    // headroom. 0: unknown.
    size_t graph_capacity_bytes() const;

private:
    StandIn stand_in_;
    std::unordered_set<const ggml_tensor*> stand_ins_;  // the ones made for the graph being foreseen
    ggml_tensor* stand_in_for(const std::string& name);
    size_t segmented_peak_bytes(ggml_cgraph* graph, const sd::ggml_graph_cut::Plan& plan, size_t cache_bytes);

public:
    // The kind of the graphs this runner computes next (e.g. "vision", "text"; "" = none): the weights each kind's
    // last graph took are remembered, so that a later graph of a kind can have its weights copied to the card ahead.
    void set_graph_kind(const char* kind) { graph_kind_ = kind != nullptr ? kind : ""; }

    // The weights the last graph of `kind` took, copied to the card now on the residency manager's transfer stream
    // (ModelManager::prefetch_params) while this runner's other graphs run; the next graph that takes any of them
    // finds them staged (the same bytes the staging would copy then, so the same results). Only where they fit with
    // `headroom_bytes` more kept free, both on the card and in this runner's budget (max_graph_vram_bytes, as every
    // graph of it): room is made by evicting other runners' idle weights, least recently used first (never this
    // runner's remembered weights, nor another runner's cached tensors or working memory), and only where that is
    // sure to make it; otherwise nothing is evicted and nothing copied. A graph of this runner that then runs short
    // drops the copy (drop_pending_prefetch). -> whether a copy was scheduled.
    bool prefetch_graph_kind(const char* kind, size_t headroom_bytes);

    void set_flash_attention_enabled(bool enabled) {
        flash_attn_enabled = enabled;
    }

    void set_sage_attention_enabled(bool enabled) {
        if (sage_attn_enabled != enabled) {
            free_cache_ctx_and_buffer();
            graph_cut_plan_cache_.graph_cut_plans.clear();
            sage_attn_enabled = enabled;
        }
    }

    void set_scale_overrides(float linear_scale, float attn_scale) {
        this->linear_scale = linear_scale;
        this->attn_scale   = attn_scale;
    }

    void set_conv2d_direct_enabled(bool enabled) {
        conv2d_direct_enabled = enabled;
    }

    void set_conv3d_direct_enabled(bool enabled) {
        conv3d_direct_enabled = enabled;
    }

    void set_circular_axes(bool circular_x, bool circular_y) {
        circular_x_enabled = circular_x;
        circular_y_enabled = circular_y;
    }

    void set_weight_adapter(const std::shared_ptr<WeightAdapter>& adapter) {
        weight_adapter = adapter;
    }

    const std::shared_ptr<WeightAdapter>& get_weight_adapter() const {
        return weight_adapter;
    }

    void set_max_graph_vram_bytes(size_t max_vram_bytes) {
        max_graph_vram_bytes = max_vram_bytes;
    }

    void set_graph_cut_layer_split_enabled(bool enabled);

    void set_graph_cut_layer_split_backend_vram_limits(const std::vector<size_t>& limits);

    void set_runtime_backends(const std::vector<ggml_backend_t>& backends);
};

#endif  // __SD_CORE_GGML_RUNNER_H__
