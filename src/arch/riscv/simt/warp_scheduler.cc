/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * Warp Scheduler implementation
 */

#include "arch/riscv/simt/warp_scheduler.hh"

#include "base/logging.hh"

namespace gem5
{

namespace RiscvISA
{

WarpScheduler::WarpScheduler(uint32_t numWarps, uint32_t wSize, WarpSchedulePolicy pol)
    : maxWarps(numWarps),
      warpSize(wSize),
      policy(pol),
      currentWarpIdx(0),
      scheduledCount(0),
      stalledCycles(0)
{
    warps.resize(maxWarps);
    for (uint32_t i = 0; i < maxWarps; ++i) {
        warps[i] = std::make_unique<Warp>(i, warpSize);
    }
}

Warp*
WarpScheduler::createWarp(Addr startPC, uint32_t numThreads)
{
    uint32_t slot = findFreeWarpSlot();
    if (slot >= maxWarps) {
        warn("No free warp slots available");
        return nullptr;
    }

    warps[slot]->initialize(startPC, numThreads);
    return warps[slot].get();
}

Warp*
WarpScheduler::getWarp(uint32_t warpId)
{
    if (warpId >= maxWarps) {
        return nullptr;
    }
    return warps[warpId].get();
}

void
WarpScheduler::releaseWarp(uint32_t warpId)
{
    if (warpId < maxWarps) {
        warps[warpId]->reset();
    }
}

Warp*
WarpScheduler::selectNextWarp()
{
    switch (policy) {
        case WarpSchedulePolicy::ROUND_ROBIN:
        case WarpSchedulePolicy::LRR:
            return scheduleRoundRobin();
        case WarpSchedulePolicy::GTO:
            return scheduleGTO();
        default:
            return scheduleRoundRobin();
    }
}

Warp*
WarpScheduler::scheduleRoundRobin()
{
    uint32_t startIdx = currentWarpIdx;
    do {
        currentWarpIdx = (currentWarpIdx + 1) % maxWarps;
        Warp* warp = warps[currentWarpIdx].get();

        if (warp->getState() == WarpState::READY) {
            warp->setState(WarpState::RUNNING);
            ++scheduledCount;
            return warp;
        }
    } while (currentWarpIdx != startIdx);

    ++stalledCycles;
    return nullptr;
}

Warp*
WarpScheduler::scheduleGTO()
{
    // Greedy-then-oldest: prefer current warp if ready, otherwise oldest ready
    Warp* current = warps[currentWarpIdx].get();
    if (current->getState() == WarpState::READY) {
        current->setState(WarpState::RUNNING);
        ++scheduledCount;
        return current;
    }

    // Find oldest ready warp (lowest ID for simplicity)
    for (uint32_t i = 0; i < maxWarps; ++i) {
        Warp* warp = warps[i].get();
        if (warp->getState() == WarpState::READY) {
            warp->setState(WarpState::RUNNING);
            currentWarpIdx = i;
            ++scheduledCount;
            return warp;
        }
    }

    ++stalledCycles;
    return nullptr;
}

void
WarpScheduler::updateWarpState(uint32_t warpId, WarpState newState)
{
    if (warpId < maxWarps) {
        warps[warpId]->setState(newState);
    }
}

bool
WarpScheduler::hasReadyWarps() const
{
    for (uint32_t i = 0; i < maxWarps; ++i) {
        if (warps[i]->getState() == WarpState::READY ||
            warps[i]->getState() == WarpState::RUNNING) {
            return true;
        }
    }
    return false;
}

uint32_t
WarpScheduler::getActiveWarpCount() const
{
    uint32_t count = 0;
    for (uint32_t i = 0; i < maxWarps; ++i) {
        WarpState state = warps[i]->getState();
        if (state != WarpState::INACTIVE && state != WarpState::COMPLETED) {
            ++count;
        }
    }
    return count;
}

void
WarpScheduler::barrierSync(uint32_t barrierId, uint32_t expectedCount)
{
    // Simple barrier implementation - block all active warps
    uint32_t arrivedCount = 0;

    for (uint32_t i = 0; i < maxWarps; ++i) {
        Warp* warp = warps[i].get();
        if (warp->getState() == WarpState::BLOCKED) {
            if (warp->arriveAtBarrier()) {
                ++arrivedCount;
            }
        }
    }

    // If all expected warps arrived, release them
    if (arrivedCount >= expectedCount) {
        for (uint32_t i = 0; i < maxWarps; ++i) {
            Warp* warp = warps[i].get();
            if (warp->getState() == WarpState::BLOCKED) {
                warp->setState(WarpState::READY);
                warp->resetBarrier();
            }
        }
    }
}

void
WarpScheduler::reset()
{
    for (uint32_t i = 0; i < maxWarps; ++i) {
        warps[i]->reset();
    }
    currentWarpIdx = 0;
    while (!readyQueue.empty()) {
        readyQueue.pop();
    }
    scheduledCount = 0;
    stalledCycles = 0;
}

uint32_t
WarpScheduler::findFreeWarpSlot() const
{
    for (uint32_t i = 0; i < maxWarps; ++i) {
        if (warps[i]->getState() == WarpState::INACTIVE) {
            return i;
        }
    }
    return maxWarps;  // No free slot
}

} // namespace RiscvISA
} // namespace gem5
