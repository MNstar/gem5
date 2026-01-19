/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * GPU Driver - Global interface for CPU to access GPU
 * This provides the bridge between SIMT instructions and GPU execution
 */

#ifndef __GPU_SIMT_GPU_DRIVER_HH__
#define __GPU_SIMT_GPU_DRIVER_HH__

#include <cstdint>
#include <memory>

#include "base/types.hh"

namespace gem5 {
namespace simt {

class GPU;
class GPUExecContext;

/**
 * GPU Driver - Singleton interface for GPU access
 *
 * This class provides the interface between CPU-side SIMT instructions
 * and the GPU execution context. When simt.enter is executed, it
 * triggers GPU kernel launch. When simt.exit is executed, it waits
 * for GPU completion.
 */
class GPUDriver
{
  public:
    static GPUDriver& getInstance() {
        static GPUDriver instance;
        return instance;
    }

    /** Register a GPU with the driver */
    void registerGPU(GPU* gpu);

    /** Get the registered GPU */
    GPU* getGPU() { return gpu; }

    /** Get GPU execution context */
    GPUExecContext* getExecContext();

    /**
     * Kernel launch interface
     * Called by simt.enter instruction
     */
    uint64_t launchKernel(Addr kernelPC, uint32_t numThreads,
                          uint32_t blockSize = 256,
                          uint32_t sharedMemSize = 49152);

    /**
     * Kernel sync interface
     * Called by simt.exit instruction
     */
    void syncKernel(uint64_t kernelId);
    void syncAllKernels();

    /**
     * Check if in GPU execution mode
     */
    bool isInGPUMode() const { return inGPUMode; }
    void setGPUMode(bool mode) { inGPUMode = mode; }

    /**
     * Get current execution state
     */
    uint64_t getCurrentKernelId() const { return currentKernelId; }

    /**
     * Thread ID queries (for SIMT instructions)
     */
    uint32_t getLaneId() const;
    uint32_t getWarpId() const;
    uint32_t getBlockId() const;
    uint32_t getGlobalThreadId() const;
    uint64_t getActiveMask() const;

    /**
     * Block/Grid dimensions (for SIMT instructions)
     */
    uint32_t getBlockDimX() const;
    uint32_t getBlockDimY() const;
    uint32_t getBlockDimZ() const;
    uint32_t getGridDimX() const;
    uint32_t getGridDimY() const;
    uint32_t getGridDimZ() const;

    /**
     * Warp voting (for SIMT instructions)
     */
    bool voteAll(bool predicate);
    bool voteAny(bool predicate);
    bool voteUni(bool predicate);
    uint64_t ballot(bool predicate);

    /**
     * Warp shuffle (for SIMT instructions)
     */
    uint64_t shuffle(uint64_t value, uint32_t srcLane);
    uint64_t shuffleUp(uint64_t value, uint32_t delta);
    uint64_t shuffleDown(uint64_t value, uint32_t delta);
    uint64_t shuffleXor(uint64_t value, uint32_t laneMask);

    /**
     * Barrier synchronization
     */
    void barrier(uint32_t barrierId = 0);

    /**
     * Shared memory access
     */
    uint8_t readSharedByte(Addr offset);
    void writeSharedByte(Addr offset, uint8_t value);
    uint32_t readSharedWord(Addr offset);
    void writeSharedWord(Addr offset, uint32_t value);

    /**
     * Divergence handling
     */
    void diverge(uint64_t takenMask, Addr reconvPC);
    void join();

    /**
     * Simulation iteration support
     * For simulating multiple threads sequentially
     */
    void setCurrentThread(uint32_t threadId);
    uint32_t getCurrentThread() const { return currentThreadId; }
    void advanceThread();

  private:
    GPUDriver() : gpu(nullptr), inGPUMode(false), 
                  currentKernelId(0), currentThreadId(0),
                  totalThreads(0), cachedLaneId(0), cachedWarpId(0),
                  cachedBlockId(0), cachedBlockDimX(1), cachedBlockDimY(1),
                  cachedBlockDimZ(1), cachedGridDimX(1), cachedGridDimY(1),
                  cachedGridDimZ(1) {}
    ~GPUDriver() = default;

    void updateCachedValues();

    GPUDriver(const GPUDriver&) = delete;
    GPUDriver& operator=(const GPUDriver&) = delete;

    GPU* gpu;
    bool inGPUMode;
    uint64_t currentKernelId;
    uint32_t currentThreadId;
    uint32_t totalThreads;

    // Cached values for current thread
    uint32_t cachedLaneId;
    uint32_t cachedWarpId;
    uint32_t cachedBlockId;
    uint32_t cachedBlockDimX, cachedBlockDimY, cachedBlockDimZ;
    uint32_t cachedGridDimX, cachedGridDimY, cachedGridDimZ;
};

} // namespace simt
} // namespace gem5

#endif // __GPU_SIMT_GPU_DRIVER_HH__
