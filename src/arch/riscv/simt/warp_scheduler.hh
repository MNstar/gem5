/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * Warp Scheduler for SIMT execution
 */

#ifndef __ARCH_RISCV_SIMT_WARP_SCHEDULER_HH__
#define __ARCH_RISCV_SIMT_WARP_SCHEDULER_HH__

#include <memory>
#include <queue>
#include <vector>

#include "arch/riscv/simt/warp.hh"
#include "base/types.hh"

namespace gem5
{

namespace RiscvISA
{

/**
 * Warp scheduling policy
 */
enum class WarpSchedulePolicy
{
    ROUND_ROBIN,    // Simple round-robin scheduling
    LRR,            // Loose round-robin
    GTO,            // Greedy then oldest
    TWO_LEVEL       // Two-level scheduling
};

/**
 * WarpScheduler - manages warp scheduling in SIMT mode
 */
class WarpScheduler
{
  private:
    std::vector<std::unique_ptr<Warp>> warps;
    uint32_t maxWarps;
    uint32_t warpSize;
    WarpSchedulePolicy policy;

    // Scheduling state
    uint32_t currentWarpIdx;
    std::queue<uint32_t> readyQueue;

    // Statistics
    uint64_t scheduledCount;
    uint64_t stalledCycles;

  public:
    WarpScheduler(uint32_t numWarps = MAX_WARPS_PER_CORE,
                  uint32_t wSize = DEFAULT_WARP_SIZE,
                  WarpSchedulePolicy pol = WarpSchedulePolicy::ROUND_ROBIN);

    ~WarpScheduler() = default;

    // Warp management
    Warp* createWarp(Addr startPC, uint32_t numThreads);
    Warp* getWarp(uint32_t warpId);
    void releaseWarp(uint32_t warpId);

    // Scheduling
    Warp* selectNextWarp();
    void updateWarpState(uint32_t warpId, WarpState newState);
    bool hasReadyWarps() const;

    // Get counts
    uint32_t getActiveWarpCount() const;
    uint32_t getMaxWarps() const { return maxWarps; }
    uint32_t getWarpSize() const { return warpSize; }

    // Policy configuration
    void setPolicy(WarpSchedulePolicy newPolicy) { policy = newPolicy; }
    WarpSchedulePolicy getPolicy() const { return policy; }

    // Barrier synchronization across warps
    void barrierSync(uint32_t barrierId, uint32_t expectedCount);

    // Reset all warps
    void reset();

  private:
    Warp* scheduleRoundRobin();
    Warp* scheduleGTO();
    uint32_t findFreeWarpSlot() const;
};

} // namespace RiscvISA
} // namespace gem5

#endif // __ARCH_RISCV_SIMT_WARP_SCHEDULER_HH__
