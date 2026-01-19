/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * Nested Kernel Support for SIMT
 */

#ifndef __ARCH_RISCV_SIMT_NESTED_KERNEL_HH__
#define __ARCH_RISCV_SIMT_NESTED_KERNEL_HH__

#include <cstdint>
#include <memory>
#include <stack>
#include <vector>

#include "arch/riscv/simt/simt_context.hh"
#include "arch/riscv/simt/warp.hh"
#include "base/types.hh"

namespace gem5
{

namespace RiscvISA
{

// Forward declarations
class NestedKernelManager;

/**
 * Kernel Launch Parameters
 */
struct KernelParams
{
    Addr kernelPC;              // Kernel entry point
    uint32_t gridDimX;          // Grid dimensions
    uint32_t gridDimY;
    uint32_t gridDimZ;
    uint32_t blockDimX;         // Block dimensions
    uint32_t blockDimY;
    uint32_t blockDimZ;
    uint32_t sharedMemSize;     // Dynamic shared memory size
    Addr argPtr;                // Pointer to kernel arguments
    uint32_t argSize;           // Size of arguments

    KernelParams()
        : kernelPC(0), gridDimX(1), gridDimY(1), gridDimZ(1),
          blockDimX(1), blockDimY(1), blockDimZ(1),
          sharedMemSize(0), argPtr(0), argSize(0) {}

    uint32_t totalThreads() const {
        return gridDimX * gridDimY * gridDimZ *
               blockDimX * blockDimY * blockDimZ;
    }

    uint32_t threadsPerBlock() const {
        return blockDimX * blockDimY * blockDimZ;
    }

    uint32_t totalBlocks() const {
        return gridDimX * gridDimY * gridDimZ;
    }
};

/**
 * Kernel State
 *
 * Represents the execution state of a kernel.
 */
struct KernelState
{
    enum class Status
    {
        PENDING,    // Waiting to be launched
        RUNNING,    // Currently executing
        SUSPENDED,  // Suspended (child kernel running)
        COMPLETED   // Finished execution
    };

    uint32_t kernelId;
    uint32_t parentKernelId;
    uint32_t depth;             // Nesting depth (0 = root)
    KernelParams params;
    Status status;

    // Execution state
    uint32_t currentBlock;
    uint32_t completedBlocks;
    std::vector<uint32_t> activeWarps;

    // Saved context for suspend/resume
    struct SavedContext
    {
        Addr pc;
        uint32_t currentBlock;
        std::vector<std::unique_ptr<Warp>> warps;
        bool valid;

        SavedContext() : pc(0), currentBlock(0), valid(false) {}
    } savedContext;

    // Statistics
    uint64_t startCycle;
    uint64_t endCycle;
    uint64_t instructionsExecuted;
    uint32_t childKernelsLaunched;

    KernelState()
        : kernelId(0), parentKernelId(UINT32_MAX), depth(0),
          status(Status::PENDING), currentBlock(0), completedBlocks(0),
          startCycle(0), endCycle(0), instructionsExecuted(0),
          childKernelsLaunched(0) {}

    bool isRoot() const { return parentKernelId == UINT32_MAX; }
    bool isCompleted() const { return status == Status::COMPLETED; }
    bool isRunning() const { return status == Status::RUNNING; }
    bool isSuspended() const { return status == Status::SUSPENDED; }
};

/**
 * Nested Kernel Manager
 *
 * Manages nested kernel launches and their execution contexts.
 * Supports dynamic parallelism similar to CUDA.
 */
class NestedKernelManager
{
  public:
    static const uint32_t MAX_NESTING_DEPTH = 24;
    static const uint32_t MAX_PENDING_KERNELS = 64;
    static const uint32_t MAX_ACTIVE_KERNELS = 8;

  private:
    // Kernel tracking
    std::vector<std::unique_ptr<KernelState>> kernels;
    std::stack<uint32_t> activeKernelStack;
    uint32_t nextKernelId;

    // Pending kernel queue (per depth level)
    std::vector<std::vector<uint32_t>> pendingQueues;

    // Current state
    uint32_t currentDepth;
    uint32_t maxDepthReached;

    // Associated SIMT context
    SimtContext* simtContext;

    // Statistics
    uint64_t totalKernelsLaunched;
    uint64_t totalKernelsCompleted;
    uint64_t maxConcurrentKernels;

  public:
    NestedKernelManager(SimtContext* ctx = nullptr)
        : nextKernelId(0), currentDepth(0), maxDepthReached(0),
          simtContext(ctx), totalKernelsLaunched(0),
          totalKernelsCompleted(0), maxConcurrentKernels(0)
    {
        pendingQueues.resize(MAX_NESTING_DEPTH);
    }

    void setSimtContext(SimtContext* ctx) { simtContext = ctx; }

    /**
     * Launch a new kernel
     *
     * @param params Kernel launch parameters
     * @param parentId Parent kernel ID (UINT32_MAX for root)
     * @return Kernel ID, or UINT32_MAX on failure
     */
    uint32_t launchKernel(const KernelParams& params,
                          uint32_t parentId = UINT32_MAX) {
        // Check nesting depth
        uint32_t depth = 0;
        if (parentId != UINT32_MAX) {
            KernelState* parent = getKernel(parentId);
            if (!parent) {
                warn("Invalid parent kernel ID: %u", parentId);
                return UINT32_MAX;
            }
            depth = parent->depth + 1;
        }

        if (depth >= MAX_NESTING_DEPTH) {
            warn("Maximum kernel nesting depth exceeded: %u", depth);
            return UINT32_MAX;
        }

        // Create new kernel state
        auto kernel = std::make_unique<KernelState>();
        kernel->kernelId = nextKernelId++;
        kernel->parentKernelId = parentId;
        kernel->depth = depth;
        kernel->params = params;
        kernel->status = KernelState::Status::PENDING;

        uint32_t kernelId = kernel->kernelId;

        // Add to pending queue
        pendingQueues[depth].push_back(kernelId);
        kernels.push_back(std::move(kernel));

        // Update parent
        if (parentId != UINT32_MAX) {
            KernelState* parent = getKernel(parentId);
            if (parent) {
                parent->childKernelsLaunched++;
            }
        }

        // Update statistics
        totalKernelsLaunched++;
        if (depth > maxDepthReached) {
            maxDepthReached = depth;
        }

        DPRINTF(SIMT, "Kernel %u launched (parent=%u, depth=%u, threads=%u)\n",
                kernelId, parentId, depth, params.totalThreads());

        return kernelId;
    }

    /**
     * Launch child kernel from current running kernel
     */
    uint32_t launchChildKernel(const KernelParams& params) {
        if (activeKernelStack.empty()) {
            // Launch as root kernel
            return launchKernel(params, UINT32_MAX);
        }
        return launchKernel(params, activeKernelStack.top());
    }

    /**
     * Start executing a kernel
     */
    bool startKernel(uint32_t kernelId) {
        KernelState* kernel = getKernel(kernelId);
        if (!kernel || kernel->status != KernelState::Status::PENDING) {
            return false;
        }

        // Suspend parent if exists
        if (!kernel->isRoot()) {
            KernelState* parent = getKernel(kernel->parentKernelId);
            if (parent && parent->isRunning()) {
                suspendKernel(kernel->parentKernelId);
            }
        }

        // Start the kernel
        kernel->status = KernelState::Status::RUNNING;
        kernel->startCycle = curTick();  // Use current tick as cycle
        activeKernelStack.push(kernelId);
        currentDepth = kernel->depth;

        // Configure SIMT context for this kernel
        if (simtContext) {
            simtContext->setGridConfig(kernel->params.gridDimX,
                                       kernel->params.gridDimY,
                                       kernel->params.gridDimZ);
            // Block config will be set per-block
        }

        // Remove from pending queue
        auto& queue = pendingQueues[kernel->depth];
        queue.erase(std::remove(queue.begin(), queue.end(), kernelId),
                    queue.end());

        DPRINTF(SIMT, "Kernel %u started\n", kernelId);
        return true;
    }

    /**
     * Suspend a kernel (when child launches)
     */
    bool suspendKernel(uint32_t kernelId) {
        KernelState* kernel = getKernel(kernelId);
        if (!kernel || !kernel->isRunning()) {
            return false;
        }

        // Save execution state
        kernel->savedContext.valid = true;
        kernel->savedContext.currentBlock = kernel->currentBlock;
        // In a full implementation, save warp states here

        kernel->status = KernelState::Status::SUSPENDED;

        // Remove from active stack
        if (!activeKernelStack.empty() && activeKernelStack.top() == kernelId) {
            activeKernelStack.pop();
        }

        DPRINTF(SIMT, "Kernel %u suspended\n", kernelId);
        return true;
    }

    /**
     * Resume a suspended kernel
     */
    bool resumeKernel(uint32_t kernelId) {
        KernelState* kernel = getKernel(kernelId);
        if (!kernel || !kernel->isSuspended()) {
            return false;
        }

        // Restore execution state
        if (kernel->savedContext.valid) {
            kernel->currentBlock = kernel->savedContext.currentBlock;
            kernel->savedContext.valid = false;
        }

        kernel->status = KernelState::Status::RUNNING;
        activeKernelStack.push(kernelId);
        currentDepth = kernel->depth;

        DPRINTF(SIMT, "Kernel %u resumed\n", kernelId);
        return true;
    }

    /**
     * Complete a kernel
     */
    bool completeKernel(uint32_t kernelId) {
        KernelState* kernel = getKernel(kernelId);
        if (!kernel) {
            return false;
        }

        kernel->status = KernelState::Status::COMPLETED;
        kernel->endCycle = curTick();

        // Remove from active stack
        if (!activeKernelStack.empty() && activeKernelStack.top() == kernelId) {
            activeKernelStack.pop();
        }

        totalKernelsCompleted++;

        // Resume parent if exists and all children completed
        if (!kernel->isRoot()) {
            KernelState* parent = getKernel(kernel->parentKernelId);
            if (parent && parent->isSuspended()) {
                // Check if all children are done
                bool allChildrenDone = true;
                for (const auto& k : kernels) {
                    if (k->parentKernelId == kernel->parentKernelId &&
                        !k->isCompleted()) {
                        allChildrenDone = false;
                        break;
                    }
                }
                if (allChildrenDone) {
                    resumeKernel(kernel->parentKernelId);
                }
            }
        }

        DPRINTF(SIMT, "Kernel %u completed\n", kernelId);
        return true;
    }

    /**
     * Get the currently executing kernel
     */
    KernelState* getCurrentKernel() {
        if (activeKernelStack.empty()) return nullptr;
        return getKernel(activeKernelStack.top());
    }

    /**
     * Get kernel by ID
     */
    KernelState* getKernel(uint32_t kernelId) {
        for (auto& k : kernels) {
            if (k->kernelId == kernelId) {
                return k.get();
            }
        }
        return nullptr;
    }

    /**
     * Get next pending kernel at highest priority depth
     */
    uint32_t getNextPendingKernel() {
        // Priority: lower depth first
        for (uint32_t d = 0; d < MAX_NESTING_DEPTH; d++) {
            if (!pendingQueues[d].empty()) {
                return pendingQueues[d].front();
            }
        }
        return UINT32_MAX;
    }

    /**
     * Check if there are pending kernels
     */
    bool hasPendingKernels() const {
        for (const auto& queue : pendingQueues) {
            if (!queue.empty()) return true;
        }
        return false;
    }

    /**
     * Check if there are active kernels
     */
    bool hasActiveKernels() const {
        return !activeKernelStack.empty();
    }

    /**
     * Synchronize - wait for all child kernels to complete
     */
    bool synchronizeChildren(uint32_t parentId) {
        bool allDone = true;
        for (const auto& k : kernels) {
            if (k->parentKernelId == parentId && !k->isCompleted()) {
                allDone = false;
                break;
            }
        }
        return allDone;
    }

    // Statistics
    uint32_t getCurrentDepth() const { return currentDepth; }
    uint32_t getMaxDepthReached() const { return maxDepthReached; }
    uint64_t getTotalKernelsLaunched() const { return totalKernelsLaunched; }
    uint64_t getTotalKernelsCompleted() const { return totalKernelsCompleted; }

    uint32_t getActiveKernelCount() const {
        uint32_t count = 0;
        for (const auto& k : kernels) {
            if (k->isRunning()) count++;
        }
        return count;
    }

    uint32_t getPendingKernelCount() const {
        uint32_t count = 0;
        for (const auto& queue : pendingQueues) {
            count += queue.size();
        }
        return count;
    }

    /**
     * Reset manager state
     */
    void reset() {
        kernels.clear();
        while (!activeKernelStack.empty()) {
            activeKernelStack.pop();
        }
        for (auto& queue : pendingQueues) {
            queue.clear();
        }
        nextKernelId = 0;
        currentDepth = 0;
        maxDepthReached = 0;
        totalKernelsLaunched = 0;
        totalKernelsCompleted = 0;
        maxConcurrentKernels = 0;
    }

    /**
     * Dump state for debugging
     */
    void dumpState() const {
        inform("Nested Kernel Manager State:");
        inform("  Active kernels: %zu", activeKernelStack.size());
        inform("  Pending kernels: %u", getPendingKernelCount());
        inform("  Current depth: %u", currentDepth);
        inform("  Max depth: %u", maxDepthReached);
        inform("  Total launched: %lu", totalKernelsLaunched);
        inform("  Total completed: %lu", totalKernelsCompleted);

        for (const auto& k : kernels) {
            const char* status = "UNKNOWN";
            switch (k->status) {
                case KernelState::Status::PENDING: status = "PENDING"; break;
                case KernelState::Status::RUNNING: status = "RUNNING"; break;
                case KernelState::Status::SUSPENDED: status = "SUSPENDED"; break;
                case KernelState::Status::COMPLETED: status = "COMPLETED"; break;
            }
            inform("  Kernel %u: parent=%u, depth=%u, status=%s, blocks=%u/%u",
                   k->kernelId, k->parentKernelId, k->depth, status,
                   k->completedBlocks, k->params.totalBlocks());
        }
    }
};

/**
 * Kernel Launch Instruction Helper
 *
 * Encodes kernel launch parameters into instruction operands.
 */
class KernelLaunchHelper
{
  public:
    // Pack grid/block dimensions into uint64_t
    static uint64_t packDimensions(uint32_t x, uint32_t y, uint32_t z) {
        return (static_cast<uint64_t>(z) << 32) |
               (static_cast<uint64_t>(y) << 16) |
               x;
    }

    // Unpack dimensions from uint64_t
    static void unpackDimensions(uint64_t packed,
                                 uint32_t& x, uint32_t& y, uint32_t& z) {
        x = packed & 0xFFFF;
        y = (packed >> 16) & 0xFFFF;
        z = (packed >> 32) & 0xFFFFFFFF;
    }

    // Create kernel params from instruction operands
    static KernelParams createParams(Addr kernelPC,
                                     uint64_t gridDim,
                                     uint64_t blockDim,
                                     uint32_t sharedMem = 0,
                                     Addr argPtr = 0,
                                     uint32_t argSize = 0) {
        KernelParams params;
        params.kernelPC = kernelPC;
        unpackDimensions(gridDim, params.gridDimX, params.gridDimY, params.gridDimZ);
        unpackDimensions(blockDim, params.blockDimX, params.blockDimY, params.blockDimZ);
        params.sharedMemSize = sharedMem;
        params.argPtr = argPtr;
        params.argSize = argSize;
        return params;
    }
};

} // namespace RiscvISA
} // namespace gem5

#endif // __ARCH_RISCV_SIMT_NESTED_KERNEL_HH__
