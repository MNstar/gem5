/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT Performance Counters and Statistics
 */

#ifndef __ARCH_RISCV_SIMT_SIMT_STATS_HH__
#define __ARCH_RISCV_SIMT_SIMT_STATS_HH__

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "base/types.hh"

namespace gem5
{

namespace RiscvISA
{

/**
 * SIMT Performance Counter IDs
 */
enum class SimtPerfCounter
{
    // Cycle counters
    CYCLES_TOTAL = 0,
    CYCLES_ACTIVE,
    CYCLES_STALLED,
    CYCLES_MEMORY_STALL,
    CYCLES_BARRIER_STALL,
    CYCLES_DIVERGENCE_STALL,

    // Instruction counters
    INSTRUCTIONS_EXECUTED,
    INSTRUCTIONS_ISSUED,
    INSTRUCTIONS_RETIRED,
    SIMT_INSTRUCTIONS,
    VECTOR_INSTRUCTIONS,
    MEMORY_INSTRUCTIONS,
    BRANCH_INSTRUCTIONS,
    BARRIER_INSTRUCTIONS,

    // Warp counters
    WARPS_LAUNCHED,
    WARPS_COMPLETED,
    WARPS_ACTIVE_MAX,
    WARPS_ACTIVE_AVG,

    // Thread counters
    THREADS_LAUNCHED,
    ACTIVE_THREADS_TOTAL,
    INACTIVE_THREADS_TOTAL,

    // Lane utilization
    LANE_ACTIVE_CYCLES,
    LANE_INACTIVE_CYCLES,

    // Branch divergence
    BRANCHES_TOTAL,
    BRANCHES_DIVERGENT,
    BRANCHES_CONVERGENT,
    RECONVERGENCE_POINTS,

    // Memory
    MEMORY_LOADS,
    MEMORY_STORES,
    MEMORY_ATOMICS,
    SHARED_MEMORY_LOADS,
    SHARED_MEMORY_STORES,
    SHARED_MEMORY_ATOMICS,
    SHARED_MEMORY_BANK_CONFLICTS,
    MEMORY_COALESCED,
    MEMORY_UNCOALESCED,
    CACHE_HITS,
    CACHE_MISSES,

    // Barriers
    BARRIERS_EXECUTED,
    BARRIER_WAIT_CYCLES,

    // Mode switching
    MODE_SWITCHES_SIMT_RVV,
    MODE_SWITCHES_RVV_SIMT,
    CYCLES_IN_SIMT_MODE,
    CYCLES_IN_RVV_MODE,
    CYCLES_IN_SCALAR_MODE,

    // Nested kernels
    NESTED_KERNEL_LAUNCHES,
    NESTED_KERNEL_MAX_DEPTH,

    NUM_COUNTERS
};

/**
 * SIMT Statistics Manager
 *
 * Manages all performance counters and statistics for SIMT execution.
 */
class SimtStatsManager
{
  private:
    static const uint32_t NUM_COUNTERS =
        static_cast<uint32_t>(SimtPerfCounter::NUM_COUNTERS);

    // Counter values
    std::array<uint64_t, NUM_COUNTERS> counters;

    // Per-warp statistics
    struct WarpStats
    {
        uint64_t instructionsExecuted;
        uint64_t cyclesActive;
        uint64_t cyclesStalled;
        uint64_t branchesTaken;
        uint64_t branchesDivergent;
        Cycles startCycle;
        Cycles endCycle;

        WarpStats() : instructionsExecuted(0), cyclesActive(0),
                      cyclesStalled(0), branchesTaken(0),
                      branchesDivergent(0), startCycle(0), endCycle(0) {}
    };
    std::map<uint32_t, WarpStats> warpStats;

    // Histogram data
    std::vector<uint64_t> activeThreadsHistogram;  // Index = num active threads
    std::vector<uint64_t> warpLatencyHistogram;    // Index = latency bucket

    // Timing
    Cycles startCycle;
    Cycles lastUpdateCycle;

    // Configuration
    uint32_t warpSize;
    uint32_t numWarps;

  public:
    SimtStatsManager(uint32_t wSize = 32, uint32_t nWarps = 64)
        : warpSize(wSize), numWarps(nWarps),
          startCycle(0), lastUpdateCycle(0)
    {
        reset();
        activeThreadsHistogram.resize(warpSize + 1, 0);
        warpLatencyHistogram.resize(1024, 0);  // Up to 1024 cycle buckets
    }

    // Counter access
    void increment(SimtPerfCounter counter, uint64_t delta = 1) {
        counters[static_cast<uint32_t>(counter)] += delta;
    }

    void set(SimtPerfCounter counter, uint64_t value) {
        counters[static_cast<uint32_t>(counter)] = value;
    }

    uint64_t get(SimtPerfCounter counter) const {
        return counters[static_cast<uint32_t>(counter)];
    }

    // Warp-specific tracking
    void warpLaunched(uint32_t warpId, Cycles cycle) {
        warpStats[warpId] = WarpStats();
        warpStats[warpId].startCycle = cycle;
        increment(SimtPerfCounter::WARPS_LAUNCHED);
    }

    void warpCompleted(uint32_t warpId, Cycles cycle) {
        if (warpStats.count(warpId)) {
            warpStats[warpId].endCycle = cycle;
            Cycles latency = cycle - warpStats[warpId].startCycle;
            if (latency < warpLatencyHistogram.size()) {
                warpLatencyHistogram[latency]++;
            }
        }
        increment(SimtPerfCounter::WARPS_COMPLETED);
    }

    void warpInstructionExecuted(uint32_t warpId, uint32_t activeThreads) {
        if (warpStats.count(warpId)) {
            warpStats[warpId].instructionsExecuted++;
        }
        increment(SimtPerfCounter::INSTRUCTIONS_EXECUTED);

        // Track active thread distribution
        if (activeThreads <= warpSize) {
            activeThreadsHistogram[activeThreads]++;
        }

        // Track lane utilization
        increment(SimtPerfCounter::ACTIVE_THREADS_TOTAL, activeThreads);
        increment(SimtPerfCounter::INACTIVE_THREADS_TOTAL, warpSize - activeThreads);
    }

    void branchExecuted(uint32_t warpId, bool divergent) {
        increment(SimtPerfCounter::BRANCHES_TOTAL);
        if (divergent) {
            increment(SimtPerfCounter::BRANCHES_DIVERGENT);
            if (warpStats.count(warpId)) {
                warpStats[warpId].branchesDivergent++;
            }
        } else {
            increment(SimtPerfCounter::BRANCHES_CONVERGENT);
        }
    }

    void memoryAccess(bool isLoad, bool isShared, bool coalesced,
                      uint32_t numAccesses = 1) {
        if (isLoad) {
            increment(isShared ? SimtPerfCounter::SHARED_MEMORY_LOADS
                               : SimtPerfCounter::MEMORY_LOADS, numAccesses);
        } else {
            increment(isShared ? SimtPerfCounter::SHARED_MEMORY_STORES
                               : SimtPerfCounter::MEMORY_STORES, numAccesses);
        }

        if (coalesced) {
            increment(SimtPerfCounter::MEMORY_COALESCED);
        } else {
            increment(SimtPerfCounter::MEMORY_UNCOALESCED);
        }
    }

    void atomicOperation(bool isShared) {
        increment(isShared ? SimtPerfCounter::SHARED_MEMORY_ATOMICS
                           : SimtPerfCounter::MEMORY_ATOMICS);
    }

    void bankConflict(uint32_t numConflicts = 1) {
        increment(SimtPerfCounter::SHARED_MEMORY_BANK_CONFLICTS, numConflicts);
    }

    void barrierExecuted(uint32_t waitCycles = 0) {
        increment(SimtPerfCounter::BARRIERS_EXECUTED);
        increment(SimtPerfCounter::BARRIER_WAIT_CYCLES, waitCycles);
    }

    void modeSwitch(bool simtToRvv) {
        if (simtToRvv) {
            increment(SimtPerfCounter::MODE_SWITCHES_SIMT_RVV);
        } else {
            increment(SimtPerfCounter::MODE_SWITCHES_RVV_SIMT);
        }
    }

    void nestedKernelLaunch(uint32_t depth) {
        increment(SimtPerfCounter::NESTED_KERNEL_LAUNCHES);
        uint64_t currentMax = get(SimtPerfCounter::NESTED_KERNEL_MAX_DEPTH);
        if (depth > currentMax) {
            set(SimtPerfCounter::NESTED_KERNEL_MAX_DEPTH, depth);
        }
    }

    // Update cycle counters
    void updateCycles(Cycles currentCycle, bool active, bool memStall,
                      bool barrierStall, bool divergenceStall) {
        Cycles delta = currentCycle - lastUpdateCycle;
        lastUpdateCycle = currentCycle;

        increment(SimtPerfCounter::CYCLES_TOTAL, delta);

        if (active) {
            increment(SimtPerfCounter::CYCLES_ACTIVE, delta);
        } else {
            increment(SimtPerfCounter::CYCLES_STALLED, delta);

            if (memStall) {
                increment(SimtPerfCounter::CYCLES_MEMORY_STALL, delta);
            }
            if (barrierStall) {
                increment(SimtPerfCounter::CYCLES_BARRIER_STALL, delta);
            }
            if (divergenceStall) {
                increment(SimtPerfCounter::CYCLES_DIVERGENCE_STALL, delta);
            }
        }
    }

    // Derived metrics
    double getLaneUtilization() const {
        uint64_t active = get(SimtPerfCounter::ACTIVE_THREADS_TOTAL);
        uint64_t inactive = get(SimtPerfCounter::INACTIVE_THREADS_TOTAL);
        uint64_t total = active + inactive;
        if (total == 0) return 0.0;
        return 100.0 * active / total;
    }

    double getBranchDivergenceRate() const {
        uint64_t total = get(SimtPerfCounter::BRANCHES_TOTAL);
        uint64_t divergent = get(SimtPerfCounter::BRANCHES_DIVERGENT);
        if (total == 0) return 0.0;
        return 100.0 * divergent / total;
    }

    double getMemoryCoalesceRate() const {
        uint64_t coalesced = get(SimtPerfCounter::MEMORY_COALESCED);
        uint64_t uncoalesced = get(SimtPerfCounter::MEMORY_UNCOALESCED);
        uint64_t total = coalesced + uncoalesced;
        if (total == 0) return 0.0;
        return 100.0 * coalesced / total;
    }

    double getIPC() const {
        uint64_t instructions = get(SimtPerfCounter::INSTRUCTIONS_EXECUTED);
        uint64_t cycles = get(SimtPerfCounter::CYCLES_ACTIVE);
        if (cycles == 0) return 0.0;
        return static_cast<double>(instructions) / cycles;
    }

    double getAverageWarpLatency() const {
        uint64_t totalLatency = 0;
        uint64_t count = 0;
        for (size_t i = 0; i < warpLatencyHistogram.size(); i++) {
            totalLatency += i * warpLatencyHistogram[i];
            count += warpLatencyHistogram[i];
        }
        if (count == 0) return 0.0;
        return static_cast<double>(totalLatency) / count;
    }

    // Reset all counters
    void reset() {
        counters.fill(0);
        warpStats.clear();
        std::fill(activeThreadsHistogram.begin(), activeThreadsHistogram.end(), 0);
        std::fill(warpLatencyHistogram.begin(), warpLatencyHistogram.end(), 0);
        startCycle = Cycles(0);
        lastUpdateCycle = Cycles(0);
    }

    // Get counter name
    static const char* getCounterName(SimtPerfCounter counter);

    // Dump all statistics
    void dump() const;
    void dumpCSV(const std::string& filename) const;
};

/**
 * SIMT Hardware Performance Monitor
 *
 * Interface to hardware performance counters accessible via CSRs.
 */
class SimtPerfMonitor
{
  public:
    static const uint32_t NUM_HW_COUNTERS = 8;

    struct CounterConfig
    {
        SimtPerfCounter event;
        bool enabled;
        bool overflow;
        uint64_t threshold;

        CounterConfig() : event(SimtPerfCounter::CYCLES_TOTAL),
                          enabled(false), overflow(false), threshold(0) {}
    };

  private:
    SimtStatsManager* statsManager;
    std::array<CounterConfig, NUM_HW_COUNTERS> hwCounters;
    std::array<uint64_t, NUM_HW_COUNTERS> counterValues;

  public:
    SimtPerfMonitor(SimtStatsManager* stats = nullptr)
        : statsManager(stats) {
        reset();
    }

    void setStatsManager(SimtStatsManager* stats) {
        statsManager = stats;
    }

    // Configure hardware counter
    void configureCounter(uint32_t counterIdx, SimtPerfCounter event,
                          bool enable = true, uint64_t threshold = 0) {
        if (counterIdx >= NUM_HW_COUNTERS) return;

        hwCounters[counterIdx].event = event;
        hwCounters[counterIdx].enabled = enable;
        hwCounters[counterIdx].threshold = threshold;
        hwCounters[counterIdx].overflow = false;
        counterValues[counterIdx] = 0;
    }

    // Read hardware counter
    uint64_t readCounter(uint32_t counterIdx) const {
        if (counterIdx >= NUM_HW_COUNTERS) return 0;
        if (!hwCounters[counterIdx].enabled) return 0;

        if (statsManager) {
            return statsManager->get(hwCounters[counterIdx].event);
        }
        return counterValues[counterIdx];
    }

    // Write hardware counter (for reset)
    void writeCounter(uint32_t counterIdx, uint64_t value) {
        if (counterIdx >= NUM_HW_COUNTERS) return;
        counterValues[counterIdx] = value;
    }

    // Check for overflow
    bool checkOverflow(uint32_t counterIdx) const {
        if (counterIdx >= NUM_HW_COUNTERS) return false;
        return hwCounters[counterIdx].overflow;
    }

    // Update counters (called each cycle)
    void update() {
        if (!statsManager) return;

        for (uint32_t i = 0; i < NUM_HW_COUNTERS; i++) {
            if (!hwCounters[i].enabled) continue;

            uint64_t value = statsManager->get(hwCounters[i].event);

            if (hwCounters[i].threshold > 0 && value >= hwCounters[i].threshold) {
                hwCounters[i].overflow = true;
            }
        }
    }

    // Get counter configuration
    const CounterConfig& getConfig(uint32_t counterIdx) const {
        static CounterConfig empty;
        if (counterIdx >= NUM_HW_COUNTERS) return empty;
        return hwCounters[counterIdx];
    }

    // Reset all counters
    void reset() {
        for (auto& cfg : hwCounters) {
            cfg = CounterConfig();
        }
        counterValues.fill(0);
    }

    // CSR interface
    uint64_t readCSR(uint32_t csrIdx) const {
        // Map CSR index to counter
        if (csrIdx >= 0xC00 && csrIdx < 0xC00 + NUM_HW_COUNTERS) {
            return readCounter(csrIdx - 0xC00);
        }
        return 0;
    }

    void writeCSR(uint32_t csrIdx, uint64_t value) {
        if (csrIdx >= 0xC00 && csrIdx < 0xC00 + NUM_HW_COUNTERS) {
            writeCounter(csrIdx - 0xC00, value);
        }
    }
};

} // namespace RiscvISA
} // namespace gem5

#endif // __ARCH_RISCV_SIMT_SIMT_STATS_HH__
