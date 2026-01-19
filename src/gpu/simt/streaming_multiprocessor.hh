/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * Streaming Multiprocessor (SM) - GPU execution unit
 */

#ifndef __GPU_SIMT_STREAMING_MULTIPROCESSOR_HH__
#define __GPU_SIMT_STREAMING_MULTIPROCESSOR_HH__

#include <vector>
#include <queue>
#include <memory>

#include "base/statistics.hh"
#include "params/SimtSM.hh"
#include "sim/sim_object.hh"

namespace gem5 {
namespace simt {

class GPU;
struct ThreadBlock;
struct KernelDescriptor;

/**
 * Warp state
 */
struct Warp
{
    uint32_t warpId;
    uint32_t warpIdInBlock;
    ThreadBlock* block;

    Addr pc;
    uint64_t activeMask;
    bool divergent;

    // Divergence stack
    struct StackEntry {
        Addr reconvergencePC;
        uint64_t activeMask;
    };
    std::vector<StackEntry> divergenceStack;

    // Execution state
    enum State {
        READY,
        WAITING_MEMORY,
        WAITING_BARRIER,
        COMPLETED
    };
    State state;

    // Per-thread registers (simplified)
    std::vector<uint64_t> intRegs;
    std::vector<double> fpRegs;

    Warp(uint32_t id, uint32_t warpSize)
        : warpId(id), warpIdInBlock(0), block(nullptr),
          pc(0), activeMask(0), divergent(false),
          state(READY),
          intRegs(warpSize * 32, 0),
          fpRegs(warpSize * 32, 0.0) {}
};

/**
 * Warp Scheduler
 */
class WarpScheduler
{
  public:
    enum Policy {
        ROUND_ROBIN,
        GREEDY_THEN_OLDEST,
        LRR,
        GTO,
        TWO_LEVEL
    };

    WarpScheduler(Policy policy, uint32_t maxWarps);

    void addWarp(Warp* warp);
    void removeWarp(Warp* warp);
    Warp* selectWarp();
    void warpStalled(Warp* warp);
    void warpReady(Warp* warp);

  private:
    Policy policy;
    uint32_t maxWarps;
    std::vector<Warp*> readyWarps;
    std::vector<Warp*> stalledWarps;
    uint32_t lastScheduled;
};

/**
 * Streaming Multiprocessor (SM)
 *
 * Each SM contains:
 * - Multiple execution lanes (SIMD units)
 * - Warp scheduler
 * - Shared memory
 * - L1 cache
 * - Register file
 */
class StreamingMultiprocessor : public SimObject
{
  public:
    using Params = SimtSMParams;

    StreamingMultiprocessor(const Params& p);
    ~StreamingMultiprocessor();

    void setGPU(GPU* gpu) { this->gpu = gpu; }

    /** Block management */
    bool canAcceptBlock() const;
    void assignBlock(ThreadBlock* block);
    void blockCompleted(ThreadBlock* block);

    /** Warp management */
    void createWarpsForBlock(ThreadBlock* block);
    void warpCompleted(Warp* warp);

    /** Execution */
    void tick();
    void executeWarp(Warp* warp);

    /** Shared memory access */
    uint8_t readSharedMem(uint32_t blockIdx, Addr offset);
    void writeSharedMem(uint32_t blockIdx, Addr offset, uint8_t val);

    /** Memory coalescing */
    void coalesceMemoryRequests(Warp* warp,
                                const std::vector<Addr>& addrs,
                                bool isWrite);

    /** Statistics */
    void regStats() override;

    /** Getters */
    uint32_t getId() const { return smId; }
    uint32_t getWarpSize() const { return warpSize; }
    uint32_t getActiveWarpCount() const { return activeWarps.size(); }
    uint32_t getActiveBlockCount() const { return activeBlocks.size(); }

  protected:
    /** Parent GPU */
    GPU* gpu;

    /** Configuration */
    const uint32_t smId;
    const uint32_t warpSize;
    const uint32_t maxWarpsPerSM;
    const uint32_t maxThreadsPerSM;
    const uint32_t maxBlocksPerSM;
    const uint32_t numLanes;

    /** Pipeline configuration */
    const uint32_t fetchWidth;
    const uint32_t issueWidth;

    /** Latencies */
    const Cycles intLatency;
    const Cycles fpLatency;
    const Cycles sfuLatency;

    /** Shared memory */
    const uint32_t sharedMemSize;
    const uint32_t sharedMemBanks;
    std::vector<std::vector<uint8_t>> sharedMemory;  // Per-block

    /** Warp scheduler */
    std::unique_ptr<WarpScheduler> scheduler;

    /** Active state */
    std::vector<Warp*> activeWarps;
    std::vector<ThreadBlock*> activeBlocks;

    /** Register file (per-warp banks) */
    uint32_t usedIntRegs;
    uint32_t usedFpRegs;

    /** Pipeline stages */
    struct PipelineStage {
        Warp* warp;
        uint32_t remainingCycles;
    };
    std::vector<PipelineStage> executionPipeline;

    /** Statistics */
    struct SMStats : public statistics::Group
    {
        SMStats(StreamingMultiprocessor* sm);

        statistics::Scalar cyclesActive;
        statistics::Scalar cyclesIdle;
        statistics::Scalar warpsExecuted;
        statistics::Scalar instructionsExecuted;
        statistics::Scalar divergentBranches;
        statistics::Scalar memoryRequests;
        statistics::Scalar coalescedRequests;
        statistics::Scalar sharedMemAccesses;
        statistics::Scalar barrierStalls;
    } stats;
};

} // namespace simt
} // namespace gem5

#endif // __GPU_SIMT_STREAMING_MULTIPROCESSOR_HH__
