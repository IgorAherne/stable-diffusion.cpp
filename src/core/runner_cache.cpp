#include "core/runner_cache.h"

#include <algorithm>
#include <iterator>
#include <new>
#include <unordered_set>

#include "core/ggml_graph_cut.h"
#include "core/util.h"

namespace sd {
    static std::unordered_set<const ggml_tensor*> cache_graph_tensors(ggml_cgraph* graph) {
        std::unordered_set<const ggml_tensor*> tensors;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            tensors.insert(ggml_graph_node(graph, i));
        }
        for (int i = 0; i < ggml_graph_cut::leaf_count(graph); ++i) {
            tensors.insert(ggml_graph_cut::leaf_tensor(graph, i));
        }
        return tensors;
    }

    CachedTensor::~CachedTensor() {
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
    }

    std::unique_ptr<CachedTensor> CachedTensor::copy(ggml_backend_t backend,
                                                     const std::string& name,
                                                     ggml_tensor* source,
                                                     ggml_status& status,
                                                     ggml_backend_buffer_t reuse) {
        status = GGML_STATUS_FAILED;
        if (ggml_graph_cut::tensor_buffer(source) == nullptr) {
            return nullptr;
        }
        status         = GGML_STATUS_ALLOC_FAILED;
        auto entry     = std::make_unique<CachedTensor>();
        entry->context = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
        if (entry->context == nullptr) {
            return nullptr;
        }
        entry->tensor = ggml_dup_tensor(entry->context, source);
        // Cut views are rebound with their original strides and offsets.
        std::copy(std::begin(source->nb), std::end(source->nb), std::begin(entry->tensor->nb));
        ggml_set_name(entry->tensor, name.c_str());
        if (reuse != nullptr) {
            // (the caller checked its type and size; its old tensor's context is gone)
            if (ggml_backend_tensor_alloc(reuse, entry->tensor, ggml_backend_buffer_get_base(reuse)) != GGML_STATUS_SUCCESS) {
                ggml_backend_buffer_free(reuse);
                return nullptr;
            }
            entry->buffer = reuse;
        } else {
            entry->buffer = ggml_backend_alloc_ctx_tensors(entry->context, backend);
        }
        if (entry->buffer == nullptr) {
            return nullptr;
        }
        if (source->view_src != nullptr || !ggml_is_contiguous(source) || source->buffer == nullptr) {
            std::vector<uint8_t> data(ggml_nbytes(source));
            ggml_backend_tensor_get(source, data.data(), 0, data.size());
            ggml_backend_tensor_set(entry->tensor, data.data(), 0, data.size());
        } else {
            // On the backend's stream, after the graph that wrote the source; both callers synchronize once after
            // all their copies (a blocking copy waited for each, ~2 ms under WDDM, three a segment of a cut graph).
            ggml_backend_tensor_copy_async(backend, backend, source, entry->tensor);
        }
        status = GGML_STATUS_SUCCESS;
        return entry;
    }

    static ggml_tensor* cached_tensor(const CachedTensors& tensors, const std::string& name) {
        auto entry = tensors.find(name);
        return entry == tensors.end() ? nullptr : entry->second->tensor;
    }

    static size_t resident_bytes(const CachedTensors& tensors, ggml_backend_dev_t device) {
        size_t bytes = 0;
        for (const auto& entry : tensors) {
            auto buffer = entry.second->buffer;
            if (buffer != nullptr && !ggml_backend_buffer_is_host(buffer) &&
                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer)) == device) {
                const size_t size = ggml_backend_buffer_get_size(buffer);
                bytes             = size > SIZE_MAX - bytes ? SIZE_MAX : bytes + size;
            }
        }
        return bytes;
    }

    ggml_tensor* RunnerCache::get(const std::string& name, bool* unparked) {
        auto entry = committed_.find(name);
        if (entry == committed_.end()) {
            return nullptr;
        }
        CachedTensor& cached = *entry->second;
        if (!cached.parked.empty()) {
            if (unparked != nullptr) {
                *unparked = true;
            }
            cached.buffer = ggml_backend_alloc_ctx_tensors(cached.context, backend_);
            if (cached.buffer == nullptr || ggml_nbytes(cached.tensor) != cached.parked.size()) {
                committed_.erase(entry);  // computed again by the caller
                return nullptr;
            }
            ggml_backend_tensor_set(cached.tensor, cached.parked.data(), 0, cached.parked.size());
            std::vector<uint8_t>().swap(cached.parked);
        }
        return cached.tensor;
    }

    bool RunnerCache::park() {
        bool parked = false;
        for (auto& entry : committed_) {
            CachedTensor& cached = *entry.second;
            if (cached.buffer == nullptr || ggml_backend_buffer_is_host(cached.buffer) || cached.tensor == nullptr ||
                cached.tensor->view_src != nullptr || !ggml_is_contiguous(cached.tensor)) {
                continue;
            }
            try {
                cached.parked.resize(ggml_nbytes(cached.tensor));
            } catch (const std::bad_alloc&) {
                std::vector<uint8_t>().swap(cached.parked);
                break;  // no RAM for it: it stays on the device (the caller then drops the entries)
            }
            ggml_backend_tensor_get(cached.tensor, cached.parked.data(), 0, cached.parked.size());
            ggml_backend_buffer_free(cached.buffer);
            cached.buffer        = nullptr;
            cached.tensor->buffer = nullptr;
            cached.tensor->data   = nullptr;
            parked                = true;
        }
        return parked;
    }

    size_t RunnerCache::parked_bytes() const {
        size_t bytes = 0;
        for (const auto& entry : committed_) {
            bytes += entry.second->parked.size();
        }
        return bytes;
    }

    void RunnerCache::stage(const std::string& name, ggml_tensor* tensor) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
            outputs_[name] = tensor;
        }
    }

    size_t RunnerCache::pending_bytes(ggml_cgraph* graph) const {
        if (outputs_.empty()) {
            return 0;
        }
        auto tensors = cache_graph_tensors(graph);
        auto buft    = ggml_backend_get_default_buffer_type(backend_);
        size_t bytes = 0;
        for (const auto& output : outputs_) {
            if (pending_.count(output.first) || !tensors.count(output.second)) {
                continue;
            }
            const size_t size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, output.second),
                                         ggml_backend_buft_get_alignment(buft));
            bytes             = size > SIZE_MAX - bytes ? SIZE_MAX : bytes + size;
        }
        return bytes;
    }

    size_t RunnerCache::resident_bytes(ggml_backend_dev_t device) const {
        const size_t committed = sd::resident_bytes(committed_, device);
        const size_t pending   = sd::resident_bytes(pending_, device);
        return pending > SIZE_MAX - committed ? SIZE_MAX : committed + pending;
    }

    ggml_status RunnerCache::capture(ggml_cgraph* graph) {
        if (outputs_.empty()) {
            return GGML_STATUS_SUCCESS;
        }
        const auto tensors = cache_graph_tensors(graph);
        for (const auto& output : outputs_) {
            if (pending_.count(output.first) || !tensors.count(output.second)) {
                continue;
            }
            GGML_ASSERT(ggml_is_contiguous(output.second));
            ggml_status status;
            auto entry = CachedTensor::copy(backend_, output.first, output.second, status);
            if (entry == nullptr) {
                return status;
            }
            pending_[output.first] = std::move(entry);
        }
        ggml_backend_synchronize(backend_);
        return GGML_STATUS_SUCCESS;
    }

    void RunnerCache::graph_end(bool success) {
        // Graph inputs can still reference the previous generation until graph end.
        if (success) {
            for (auto& entry : pending_) {
                committed_[entry.first] = std::move(entry.second);
            }
        }
        pending_.clear();
        outputs_.clear();
    }

    void RunnerCache::clear() {
        graph_end(false);
        committed_.clear();
    }

    void RunnerCache::retain(const std::function<bool(const std::string&)>& keep) {
        for (auto it = committed_.begin(); it != committed_.end();) {
            it = keep && keep(it->first) ? std::next(it) : committed_.erase(it);
        }
    }

    ggml_tensor* GraphCutTensorCache::get(const std::string& name) const {
        return cached_tensor(tensors_, name);
    }

    size_t GraphCutTensorCache::resident_bytes(ggml_backend_dev_t device) const {
        size_t bytes = sd::resident_bytes(tensors_, device);
        for (const auto& spare : spare_) {
            auto buffer = spare->buffer;
            if (buffer != nullptr && !ggml_backend_buffer_is_host(buffer) &&
                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer)) == device) {
                const size_t size = ggml_backend_buffer_get_size(buffer);
                bytes             = size > SIZE_MAX - bytes ? SIZE_MAX : bytes + size;
            }
        }
        return bytes;
    }

    // The cache's two rules for its buffers, each written once: for the cache's own tensors (prune, capture) and for
    // what it will hold, by size alone (estimate_output_bytes, foresee_resident_bytes).

    // The cuts no later segment reads go; the first of them that can_spare accepts stay as spares, MAX_SPARES at most.
    static constexpr size_t MAX_SPARES = 2;
    template <typename Cuts, typename Spares, typename CanSpare>
    static void prune_cuts(Cuts& cuts, Spares& spares, const std::unordered_set<std::string>& keep_names, CanSpare can_spare) {
        for (auto it = cuts.begin(); it != cuts.end();) {
            if (keep_names.count(it->first)) {
                ++it;
                continue;
            }
            if (spares.size() < MAX_SPARES && can_spare(it->second)) {
                spares.push_back(std::move(it->second));
            }
            it = cuts.erase(it);
        }
    }

    // A new cut of `bytes` is written into the first spare of exactly that size -> that spare, or spares.end().
    template <typename Spares, typename BytesOf>
    static auto spare_for(Spares& spares, size_t bytes, BytesOf bytes_of) {
        return bytes == 0 ? spares.end()
                          : std::find_if(spares.begin(), spares.end(), [&](const auto& spare) { return bytes_of(spare) == bytes; });
    }

    // -> whether a spare took the new cut, where the spares are known by size alone
    static bool take_spare(std::vector<size_t>& spares, size_t bytes) {
        auto spare = spare_for(spares, bytes, [](size_t spare_bytes) { return spare_bytes; });
        if (spare == spares.end()) {
            return false;
        }
        spares.erase(spare);
        return true;
    }

    // The device bytes capture() gives a cut (0: none).
    static size_t cut_buffer_bytes(ggml_backend_buffer_type_t buffer_type, ggml_tensor* output) {
        const size_t need = buffer_type != nullptr
                                ? ggml_backend_buft_get_alloc_size(buffer_type, ggml_graph_cut::cache_source_tensor(output))
                                : 0;
        return need == 0 ? 0 : GGML_PAD(need, ggml_backend_buft_get_alignment(buffer_type));
    }

    // The device bytes capture() gives each of a segment's outputs that later segments read, by name.
    static std::vector<std::pair<std::string, size_t>> cut_output_sizes(ggml_cgraph* graph,
                                                                        const ggml_graph_cut::Segment& segment,
                                                                        ggml_backend_buffer_type_t buffer_type) {
        std::vector<std::pair<std::string, size_t>> sizes;
        for (size_t output_idx = 0; output_idx < segment.output_node_indices.size(); ++output_idx) {
            ggml_tensor* output = ggml_graph_cut::output_tensor(graph, segment, output_idx);
            if (output == nullptr || !ggml_graph_cut::is_graph_cut_tensor(output) ||
                !segment.future_cut_names.count(output->name)) {
                continue;
            }
            sizes.emplace_back(output->name, cut_buffer_bytes(buffer_type, output));
        }
        return sizes;
    }

    size_t GraphCutTensorCache::estimate_output_bytes(
        ggml_cgraph* graph,
        const ggml_graph_cut::Segment& segment) const {
        ggml_backend_buffer_type_t buffer_type =
            ggml_backend_get_default_buffer_type(backend_);
        if (buffer_type == nullptr) {
            return SIZE_MAX;
        }
        // An output that capture() will place in a spare buffer allocates nothing: the spare is already counted in
        // resident_bytes.
        std::vector<size_t> spares;
        for (const auto& spare : spare_) {
            if (ggml_backend_buffer_get_type(spare->buffer) == buffer_type) {
                spares.push_back(ggml_backend_buffer_get_size(spare->buffer));
            }
        }
        size_t total_size = 0;
        for (const auto& output : cut_output_sizes(graph, segment, buffer_type)) {
            const size_t tensor_size = output.second;
            if (take_spare(spares, tensor_size)) {
                continue;
            }
            total_size = tensor_size > SIZE_MAX - total_size ? SIZE_MAX : total_size + tensor_size;
        }
        return total_size;
    }

    std::vector<size_t> GraphCutTensorCache::foresee_resident_bytes(ggml_cgraph* graph, const ggml_graph_cut::Plan& plan) const {
        std::vector<size_t> held(plan.segments.size(), 0);
        ggml_backend_buffer_type_t buffer_type = ggml_backend_get_default_buffer_type(backend_);
        if (buffer_type == nullptr) {
            return held;
        }
        std::map<std::string, size_t> cuts;
        std::vector<size_t> spares;
        auto total = [&]() {
            size_t bytes = 0;
            for (const auto& cut : cuts) {
                bytes += cut.second;
            }
            for (size_t spare : spares) {
                bytes += spare;
            }
            return bytes;
        };
        auto any_cut = [](size_t) { return true; };
        for (size_t index = 0; index < plan.segments.size(); ++index) {
            const auto& segment = plan.segments[index];
            prune_cuts(cuts, spares, segment.live_cut_names, any_cut);
            const size_t before = total();
            for (const auto& output : cut_output_sizes(graph, segment, buffer_type)) {
                take_spare(spares, output.second);
                cuts[output.first] = output.second;
            }
            held[index] = std::max(before, total());
            prune_cuts(cuts, spares, segment.future_cut_names, any_cut);
        }
        return held;
    }

    void GraphCutTensorCache::prune(const std::unordered_set<std::string>& keep_names) {
        prune_cuts(tensors_, spare_, keep_names, [](const std::unique_ptr<CachedTensor>& cut) {
            return cut != nullptr && cut->buffer != nullptr && !ggml_backend_buffer_is_host(cut->buffer);
        });
    }

    ggml_status GraphCutTensorCache::capture(ggml_cgraph* graph,
                                             const ggml_graph_cut::Segment& segment,
                                             const char* log_desc) {
        size_t copied_bytes = 0;
        size_t copied_count = 0;
        for (int index : segment.output_node_indices) {
            auto output = ggml_graph_node(graph, index);
            if (!ggml_graph_cut::is_graph_cut_tensor(output) ||
                !segment.future_cut_names.count(output->name)) {
                continue;
            }
            ggml_status status;
            ggml_backend_buffer_t reuse     = nullptr;
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
            auto spare                      = spare_for(spare_, cut_buffer_bytes(buft, output), [&](const std::unique_ptr<CachedTensor>& entry) {
                return ggml_backend_buffer_get_type(entry->buffer) == buft ? ggml_backend_buffer_get_size(entry->buffer) : 0;
            });
            if (spare != spare_.end()) {
                reuse            = (*spare)->buffer;
                (*spare)->buffer = nullptr;  // (~CachedTensor frees its context only)
                spare_.erase(spare);
            }
            auto entry = CachedTensor::copy(backend_, output->name, ggml_graph_cut::cache_source_tensor(output), status, reuse);
            if (entry == nullptr) {
                LOG_ERROR("%s failed to capture graph cut tensor: %s", log_desc, output->name);
                return status;
            }
            const size_t size = ggml_backend_buffer_get_size(entry->buffer);
            copied_bytes      = size > SIZE_MAX - copied_bytes ? SIZE_MAX : copied_bytes + size;
            ++copied_count;
            tensors_[output->name] = std::move(entry);
        }
        ggml_backend_synchronize(backend_);
        if (copied_count > 0) {
            LOG_DEBUG("%s graph cut cache added %6.2f MB (%zu tensors)",
                      log_desc, copied_bytes / (1024.f * 1024.f), copied_count);
        }
        return GGML_STATUS_SUCCESS;
    }
}
