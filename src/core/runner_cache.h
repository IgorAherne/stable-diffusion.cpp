#ifndef __SD_CORE_RUNNER_CACHE_H__
#define __SD_CORE_RUNNER_CACHE_H__

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "ggml-backend.h"

namespace sd::ggml_graph_cut {
    struct Segment;
    struct Plan;
}

namespace sd {
    struct CachedTensor {
        ggml_context* context        = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_tensor* tensor          = nullptr;
        // The bytes of an entry parked in RAM (RunnerCache::park): no device buffer until it is asked for again.
        std::vector<uint8_t> parked;
        ~CachedTensor();
        static std::unique_ptr<CachedTensor> copy(ggml_backend_t backend,
                                                  const std::string& name,
                                                  ggml_tensor* source,
                                                  ggml_status& status,
                                                  ggml_backend_buffer_t reuse = nullptr);
    };
    using CachedTensors = std::map<std::string, std::unique_ptr<CachedTensor>>;

    class RunnerCache {
        ggml_backend_t backend_;
        CachedTensors committed_;
        CachedTensors pending_;
        std::map<std::string, ggml_tensor*> outputs_;

    public:
        explicit RunnerCache(ggml_backend_t backend)
            : backend_(backend) {}
        RunnerCache(const RunnerCache&)            = delete;
        RunnerCache& operator=(const RunnerCache&) = delete;

        // A parked entry is copied back to the device first (nullptr, and the entry dropped, when that fails);
        // *unparked says it was parked.
        ggml_tensor* get(const std::string& name, bool* unparked = nullptr);
        // The committed entries' bytes moved to RAM and their device buffers freed (outside a graph); false when
        // there was nothing on the device. The same bytes come back at the next get().
        bool park();
        size_t parked_bytes() const;
        void stage(const std::string& name, ggml_tensor* tensor);
        const std::map<std::string, ggml_tensor*>& outputs() const { return outputs_; }
        size_t pending_bytes(ggml_cgraph* graph) const;
        size_t resident_bytes(ggml_backend_dev_t device) const;
        bool empty() const { return committed_.empty(); }
        ggml_status capture(ggml_cgraph* graph);
        void graph_end(bool success);
        void clear();
        // Drops the committed entries keep() rejects (outside a graph).
        void retain(const std::function<bool(const std::string&)>& keep);
    };

    class GraphCutTensorCache {
        ggml_backend_t backend_;
        CachedTensors tensors_;
        // Buffers of pruned cuts, for the next capture of the same size: a cut graph's segments pass on equal-sized
        // tensors, and a new device buffer is filled with zeros by the driver at its first use (Windows: ~24 ms a
        // GB). Freed with the graph's end (clear).
        std::vector<std::unique_ptr<CachedTensor>> spare_;
        static constexpr size_t MAX_SPARES = 2;

    public:
        explicit GraphCutTensorCache(ggml_backend_t backend)
            : backend_(backend) {}
        ggml_tensor* get(const std::string& name) const;
        size_t resident_bytes(ggml_backend_dev_t device) const;
        size_t estimate_output_bytes(ggml_cgraph* graph,
                                     const ggml_graph_cut::Segment& segment) const;
        // The bytes this cache would hold on the device while each segment of the plan runs, from an empty cache:
        // the cuts kept for later segments, the spares and the segment's own new outputs, by the rules of prune and
        // capture.
        std::vector<size_t> foresee_resident_bytes(ggml_cgraph* graph, const ggml_graph_cut::Plan& plan) const;
        ggml_status capture(ggml_cgraph* graph, const ggml_graph_cut::Segment& segment, const char* log_desc);
        void prune(const std::unordered_set<std::string>& keep_names);
        void clear() {
            tensors_.clear();
            spare_.clear();
        }
    };
}

#endif  // __SD_CORE_RUNNER_CACHE_H__
