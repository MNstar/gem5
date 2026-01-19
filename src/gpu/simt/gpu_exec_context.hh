/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * GPU Execution Context - Manages GPU-side execution of SIMT kernels
 */

#ifndef __GPU_SIMT_GPU_EXEC_CONTEXT_HH__
#define __GPU_SIMT_GPU_EXEC_CONTEXT_HH__

#include <cstdint>
#include <vector>
#include <memory>
#include <functional>

#include "base/types.hh"
#include "sim/eventq.hh"

namespace gem5 {

class ThreadContext;
class System;

namespace simt {

class GPU;
class StreamingMultiprocessor;
struct Warp;
struct ThreadBlock;
struct KernelDescriptor;

/**
 * GPU Thread State - Per-thread execution state
 */
struct GPUThreadState
{
    uint32_t threadId;      // Global thread ID
    uint32_t laneId;        // Lane within warp
    uint32_t warpId;        // Warp ID
    uint32_t blockId;       // Block ID
    
    // Thread position in block
    uint32_t threadIdX, threadIdY, threadIdZ;
    
    // Register state
    std::vector<uint64_t> intRegs;
    std::vector<double> fpRegs;
    
    // Execution state
    Addr pc;
    bool active;
    bool atBarrier;
    bool completed;
    
    GPUThreadState(uint32_t tid, uint32_t numIntRegs = 32, uint32_t numFpRegs = 32)
        : threadId(tid), laneId(0), warpId(0), blockId(0),
          threadIdX(0), threadIdY(0), threadIdZ(0),
          intRegs(numIntRegs, 0), fpRegs(numFpRegs, 0.0),
          pc(0), active(true), atBarrier(false), completed(false)
    {}
};

/**
 * GPU Warp State - Warp-level execution state
 */
struct GPUWarpState
{
    uint32_t warpId;
    uint32_t warpSize;
    ThreadBlock* block;
    
    // Active mask
    uint64_t activeMask;
    uint64_t initialMask;
    
    // Divergence stack
    struct DivergenceEntry {
        Addr reconvergencePC;
        uint64_t activeMask;
        uint64_t pendingMask;
    };
    std::vector<DivergenceEntry> divergenceStack;
    
    // Thread states
    std::vector<GPUThreadState> threads;
    
    // Current PC (for non-divergent execution)
    Addr pc;
    
    // Execution state
    enum State {
        READY,
        EXECUTING,
        WAITING_MEMORY,
        WAITING_BARRIER,
        COMPLETED
    };
    State state;
    
    // Barrier state
    uint32_t barrierCount;
    uint32_t barrierId;
    
    GPUWarpState(uint32_t id, uint32_t size)
        : warpId(id), warpSize(size), block(nullptr),
          activeMask(0), initialMask(0), pc(0),
          state(READY), barrierCount(0), barrierId(0)
    {
        threads.reserve(size);
    }
    
    void initThreads(uint32_t startTid, uint32_t numThreads, Addr startPC) {
        activeMask = 0;
        for (uint32_t i = 0; i < numThreads && i < warpSize; i++) {
            threads.emplace_back(startTid + i);
            threads.back().laneId = i;
            threads.back().warpId = warpId;
            threads.back().pc = startPC;
            activeMask |= (1ULL << i);
        }
        initialMask = activeMask;
        pc = startPC;
    }
    
    uint32_t activeThreadCount() const {
        return __builtin_popcountll(activeMask);
    }
    
    bool isActive(uint32_t laneId) const {
        return (activeMask >> laneId) & 1;
    }
};

/**
 * GPU Block State - Thread block execution state
 */
struct GPUBlockState
{
    uint32_t blockId;
    uint32_t blockIdX, blockIdY, blockIdZ;
    
    // Block dimensions
    uint32_t blockDimX, blockDimY, blockDimZ;
    
    // Warps in this block
    std::vector<std::unique_ptr<GPUWarpState>> warps;
    
    // Shared memory
    std::vector<uint8_t> sharedMemory;
    uint32_t sharedMemSize;
    
    // Barrier state
    uint32_t warpsAtBarrier;
    uint32_t totalWarps;
    
    // Execution state
    bool completed;
    StreamingMultiprocessor* assignedSM;
    
    GPUBlockState(uint32_t id, uint32_t dimX, uint32_t dimY, uint32_t dimZ,
                  uint32_t sharedSize = 49152)
        : blockId(id), blockIdX(0), blockIdY(0), blockIdZ(0),
          blockDimX(dimX), blockDimY(dimY), blockDimZ(dimZ),
          sharedMemory(sharedSize, 0), sharedMemSize(sharedSize),
          warpsAtBarrier(0), totalWarps(0), completed(false), assignedSM(nullptr)
    {}
    
    uint32_t threadsPerBlock() const {
        return blockDimX * blockDimY * blockDimZ;
    }
    
    // Shared memory access
    template<typename T>
    T readShared(Addr offset) const {
        if (offset + sizeof(T) <= sharedMemSize) {
            return *reinterpret_cast<const T*>(&sharedMemory[offset]);
        }
        return T{};
    }
    
    template<typename T>
    void writeShared(Addr offset, T value) {
        if (offset + sizeof(T) <= sharedMemSize) {
            *reinterpret_cast<T*>(&sharedMemory[offset]) = value;
        }
    }
};

/**
 * GPU Kernel State - Kernel execution state
 */
struct GPUKernelState
{
    uint64_t kernelId;
    Addr kernelPC;
    Addr kernelEndPC;
    
    // Grid dimensions
    uint32_t gridDimX, gridDimY, gridDimZ;
    
    // Block dimensions
    uint32_t blockDimX, blockDimY, blockDimZ;
    
    // Shared memory size
    uint32_t sharedMemSize;
    
    // Kernel arguments
    Addr argPtr;
    uint32_t argSize;
    std::vector<uint8_t> args;
    
    // Blocks
    std::vector<std::unique_ptr<GPUBlockState>> blocks;
    
    // Execution state
    uint32_t blocksCompleted;
    uint32_t totalBlocks;
    bool completed;
    
    // Timing
    Tick startTick;
    Tick endTick;
    
    GPUKernelState(uint64_t id)
        : kernelId(id), kernelPC(0), kernelEndPC(0),
          gridDimX(1), gridDimY(1), gridDimZ(1),
          blockDimX(1), blockDimY(1), blockDimZ(1),
          sharedMemSize(0), argPtr(0), argSize(0),
          blocksCompleted(0), totalBlocks(0), completed(false),
          startTick(0), endTick(0)
    {}
    
    uint32_t totalThreads() const {
        return gridDimX * gridDimY * gridDimZ *
               blockDimX * blockDimY * blockDimZ;
    }
};

/**
 * GPU Execution Context - Main interface for GPU execution
 */
class GPUExecContext
{
  public:
    GPUExecContext(GPU* gpu);
    ~GPUExecContext();
    
    /**
     * Launch a kernel on the GPU
     * Called when simt.enter is executed
     */
    uint64_t launchKernel(Addr kernelPC, uint32_t numThreads,
                          uint32_t blockDimX = 256,
                          uint32_t blockDimY = 1,
                          uint32_t blockDimZ = 1,
                          uint32_t sharedMemSize = 49152);
    
    /**
     * Wait for kernel completion
     * Called when simt.exit is executed
     */
    void syncKernel(uint64_t kernelId);
    
    /**
     * Check if kernel is complete
     */
    bool isKernelComplete(uint64_t kernelId) const;
    
    /**
     * Execute one cycle of GPU computation
     */
    void tick();
    
    /**
     * Get thread-specific values for SIMT instructions
     */
    uint32_t getThreadId(uint32_t warpId, uint32_t laneId) const;
    uint32_t getLaneId() const;
    uint32_t getWarpId() const;
    uint32_t getBlockId() const;
    uint64_t getActiveMask() const;
    
    /**
     * Get block/grid dimensions
     */
    uint32_t getBlockDimX() const;
    uint32_t getBlockDimY() const;
    uint32_t getBlockDimZ() const;
    uint32_t getGridDimX() const;
    uint32_t getGridDimY() const;
    uint32_t getGridDimZ() const;
    
    /**
     * Warp-level operations
     */
    bool voteAll(uint64_t mask, bool predicate);
    bool voteAny(uint64_t mask, bool predicate);
    bool voteUni(uint64_t mask, bool predicate);
    uint64_t ballot(uint64_t mask, bool predicate);
    
    /**
     * Shuffle operations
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
     * Get current execution state
     */
    GPUKernelState* getCurrentKernel() { return currentKernel; }
    GPUBlockState* getCurrentBlock() { return currentBlock; }
    GPUWarpState* getCurrentWarp() { return currentWarp; }
    
    /**
     * Set current execution context (for instruction execution)
     */
    void setCurrentWarp(GPUWarpState* warp) { currentWarp = warp; }
    void setCurrentBlock(GPUBlockState* block) { currentBlock = block; }
    void setCurrentLane(uint32_t lane) { currentLane = lane; }
    
  private:
    GPU* gpu;
    
    // Current execution state
    GPUKernelState* currentKernel;
    GPUBlockState* currentBlock;
    GPUWarpState* currentWarp;
    uint32_t currentLane;
    
    // Active kernels
    std::vector<std::unique_ptr<GPUKernelState>> activeKernels;
    uint64_t nextKernelId;
    
    // Helper functions
    void createBlocksForKernel(GPUKernelState* kernel);
    void scheduleBlocksToSMs(GPUKernelState* kernel);
    void executeWarp(GPUWarpState* warp);
    void handleBarrier(GPUWarpState* warp, uint32_t barrierId);
    void checkBlockCompletion(GPUBlockState* block);
    void checkKernelCompletion(GPUKernelState* kernel);
};

} // namespace simt
} // namespace gem5

#endif // __GPU_SIMT_GPU_EXEC_CONTEXT_HH__
