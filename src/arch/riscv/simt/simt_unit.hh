/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT Execution Unit - Multi-lane parallel execution pipeline
 */

#ifndef __ARCH_RISCV_SIMT_SIMT_UNIT_HH__
#define __ARCH_RISCV_SIMT_SIMT_UNIT_HH__

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <queue>
#include <vector>

#include "arch/riscv/simt/simt_context.hh"
#include "arch/riscv/simt/warp.hh"
#include "arch/riscv/simt/warp_scheduler.hh"
#include "base/statistics.hh"
#include "base/types.hh"
#include "sim/clocked_object.hh"

namespace gem5
{

namespace RiscvISA
{

// Forward declarations
class SimtUnit;

/**
 * Lane Execution State
 * Represents the execution state of a single lane in the SIMT unit
 */
struct LaneState
{
    bool active;              // Is this lane active?
    uint32_t laneId;          // Lane index within warp
    Addr pc;                  // Program counter
    uint64_t result;          // Execution result
    bool hasResult;           // Does this lane have a valid result?
    bool memAccess;           // Is this a memory access?
    Addr memAddr;             // Memory address for load/store
    uint64_t memData;         // Data for store
    bool isLoad;              // Is this a load operation?
    bool isStore;             // Is this a store operation?

    LaneState() : active(false), laneId(0), pc(0), result(0),
                  hasResult(false), memAccess(false), memAddr(0),
                  memData(0), isLoad(false), isStore(false) {}

    void reset() {
        active = false;
        hasResult = false;
        memAccess = false;
        isLoad = false;
        isStore = false;
    }
};

/**
 * Warp Execution State
 * Tracks the execution state of an entire warp
 */
struct WarpExecState
{
    Warp* warp;
    Addr pc;
    std::vector<LaneState> lanes;
    bool executing;
    bool memoryPhase;         // In memory access phase
    bool writebackPhase;      // In writeback phase
    uint32_t completedLanes;  // Number of lanes that completed
    Cycles startCycle;        // When execution started

    WarpExecState(uint32_t warpSize = 32)
        : warp(nullptr), pc(0), lanes(warpSize),
          executing(false), memoryPhase(false),
          writebackPhase(false), completedLanes(0), startCycle(0)
    {
        for (uint32_t i = 0; i < warpSize; i++) {
            lanes[i].laneId = i;
        }
    }

    void reset() {
        warp = nullptr;
        executing = false;
        memoryPhase = false;
        writebackPhase = false;
        completedLanes = 0;
        for (auto& lane : lanes) {
            lane.reset();
        }
    }
};

/**
 * SIMT Pipeline Stage
 */
enum class SimtPipelineStage
{
    FETCH,
    DECODE,
    EXECUTE,
    MEMORY,
    WRITEBACK,
    NUM_STAGES
};

/**
 * SIMT Execution Unit
 *
 * Implements a multi-lane parallel execution pipeline for SIMT execution.
 * Manages warp scheduling, lane execution, and memory coalescing.
 */
class SimtUnit
{
  public:
    struct Config
    {
        uint32_t numLanes;        // Number of execution lanes
        uint32_t warpSize;        // Threads per warp
        uint32_t maxActiveWarps;  // Maximum concurrent warps
        uint32_t numMemPorts;     // Memory ports for coalescing
        uint32_t schedLatency;    // Scheduler latency
        uint32_t execLatency;     // ALU execution latency
        uint32_t memLatency;      // Memory access latency

        Config()
            : numLanes(32), warpSize(32), maxActiveWarps(8),
              numMemPorts(4), schedLatency(1), execLatency(1),
              memLatency(4) {}
    };

  private:
    Config config;
    SimtContext* simtContext;
    WarpScheduler* scheduler;

    // Pipeline state
    std::vector<WarpExecState> activeWarps;
    std::queue<Warp*> readyQueue;

    // Execution lanes
    std::vector<LaneState> executionLanes;

    // Memory coalescing
    struct CoalescedMemRequest
    {
        Addr baseAddr;
        uint32_t size;
        std::vector<uint32_t> laneIds;
        std::vector<Addr> laneAddrs;
        bool isLoad;
        bool completed;
    };
    std::queue<CoalescedMemRequest> pendingMemRequests;

    // Statistics
    struct SimtUnitStats
    {
        uint64_t cyclesExecuting;
        uint64_t warpsExecuted;
        uint64_t instructionsExecuted;
        uint64_t lanesActive;
        uint64_t lanesInactive;
        uint64_t memoryCoalesced;
        uint64_t memoryUncoalesced;
        uint64_t divergentBranches;
        uint64_t convergentBranches;
        uint64_t barrierStalls;

        SimtUnitStats() { reset(); }
        void reset() {
            cyclesExecuting = 0;
            warpsExecuted = 0;
            instructionsExecuted = 0;
            lanesActive = 0;
            lanesInactive = 0;
            memoryCoalesced = 0;
            memoryUncoalesced = 0;
            divergentBranches = 0;
            convergentBranches = 0;
            barrierStalls = 0;
        }
    } stats;

  public:
    SimtUnit(SimtContext* ctx, const Config& cfg = Config());
    ~SimtUnit() = default;

    // Configuration
    void setConfig(const Config& cfg) { config = cfg; }
    const Config& getConfig() const { return config; }

    // Pipeline control
    void tick();
    void reset();
    bool isIdle() const;

    // Warp management
    void submitWarp(Warp* warp);
    void retireWarp(Warp* warp);
    uint32_t getActiveWarpCount() const;

    // Lane execution
    void executeLane(uint32_t laneId, LaneState& state);
    void executeAllLanes(WarpExecState& warpState);

    // Memory coalescing
    CoalescedMemRequest coalesceMemoryAccesses(
        const std::vector<LaneState>& lanes);
    void issueMemoryRequest(const CoalescedMemRequest& req);
    void completeMemoryRequest(const CoalescedMemRequest& req);

    // Branch handling
    void handleBranchDivergence(WarpExecState& warpState,
                                const ThreadMask<>& takenMask,
                                Addr takenPC, Addr notTakenPC);
    void handleReconvergence(WarpExecState& warpState);

    // Barrier synchronization
    void handleBarrier(WarpExecState& warpState, uint32_t barrierId);

    // Statistics
    const SimtUnitStats& getStats() const { return stats; }
    void resetStats() { stats.reset(); }
    void dumpStats() const;

    // Debug
    void dumpState() const;

  private:
    // Pipeline stages
    void stageFetch();
    void stageDecode();
    void stageExecute();
    void stageMemory();
    void stageWriteback();

    // Helper functions
    bool canIssueWarp() const;
    Warp* selectNextWarp();
    void updateWarpState(WarpExecState& state);
    void collectResults(WarpExecState& state);
};

/**
 * Memory Coalescer
 *
 * Coalesces memory accesses from multiple lanes into fewer transactions.
 */
class MemoryCoalescer
{
  public:
    static constexpr uint32_t CACHE_LINE_SIZE = 64;
    static constexpr uint32_t MAX_COALESCE_SIZE = 128;

    struct CoalesceResult
    {
        std::vector<Addr> baseAddrs;
        std::vector<uint32_t> sizes;
        std::vector<std::vector<uint32_t>> laneGroups;
    };

    static CoalesceResult coalesce(
        const std::vector<Addr>& addrs,
        const std::vector<uint32_t>& sizes,
        const ThreadMask<>& activeMask);

    static bool canCoalesce(Addr addr1, Addr addr2, uint32_t size);

    static uint32_t getCoalesceEfficiency(const CoalesceResult& result,
                                          uint32_t numActiveThreads);
};

/**
 * Scoreboard for tracking register dependencies
 */
class SimtScoreboard
{
  private:
    static const uint32_t NUM_REGS = 32;
    static const uint32_t MAX_WARPS = 64;

    // Per-warp, per-register dependency tracking
    std::array<std::array<bool, NUM_REGS>, MAX_WARPS> regBusy;
    std::array<std::array<uint32_t, NUM_REGS>, MAX_WARPS> regProducer;

  public:
    SimtScoreboard() { reset(); }

    void reset() {
        for (auto& warp : regBusy) {
            warp.fill(false);
        }
    }

    bool checkDependency(uint32_t warpId, uint32_t regIdx) const {
        return regBusy[warpId][regIdx];
    }

    void setProducer(uint32_t warpId, uint32_t regIdx, uint32_t instId) {
        regBusy[warpId][regIdx] = true;
        regProducer[warpId][regIdx] = instId;
    }

    void clearProducer(uint32_t warpId, uint32_t regIdx) {
        regBusy[warpId][regIdx] = false;
    }

    bool hasHazard(uint32_t warpId,
                   const std::vector<uint32_t>& srcRegs,
                   const std::vector<uint32_t>& dstRegs) const {
        for (uint32_t reg : srcRegs) {
            if (regBusy[warpId][reg]) return true;
        }
        for (uint32_t reg : dstRegs) {
            if (regBusy[warpId][reg]) return true;
        }
        return false;
    }
};

/**
 * Operand Collector
 *
 * Collects operands for all lanes in a warp before execution.
 */
class OperandCollector
{
  public:
    struct CollectorEntry
    {
        uint32_t warpId;
        uint32_t numOperands;
        uint32_t collectedOperands;
        std::vector<std::vector<uint64_t>> operandData;  // [operand][lane]
        bool ready;

        CollectorEntry(uint32_t numOps = 0, uint32_t numLanes = 32)
            : warpId(0), numOperands(numOps), collectedOperands(0),
              operandData(numOps, std::vector<uint64_t>(numLanes, 0)),
              ready(false) {}
    };

  private:
    static const uint32_t NUM_ENTRIES = 8;
    std::array<CollectorEntry, NUM_ENTRIES> entries;
    uint32_t numUsed;

  public:
    OperandCollector() : numUsed(0) {}

    bool allocate(uint32_t warpId, uint32_t numOperands,
                  uint32_t numLanes, uint32_t& entryId);
    void collectOperand(uint32_t entryId, uint32_t opIdx,
                        uint32_t laneId, uint64_t value);
    bool isReady(uint32_t entryId) const;
    const CollectorEntry& getEntry(uint32_t entryId) const;
    void release(uint32_t entryId);
    void reset();
};

} // namespace RiscvISA
} // namespace gem5

#endif // __ARCH_RISCV_SIMT_SIMT_UNIT_HH__
