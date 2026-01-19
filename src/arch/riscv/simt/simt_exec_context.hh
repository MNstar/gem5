/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT Execution Context wrapper for RISC-V
 */

#ifndef __ARCH_RISCV_SIMT_EXEC_CONTEXT_HH__
#define __ARCH_RISCV_SIMT_EXEC_CONTEXT_HH__

#include <cstdint>
#include <memory>

#include "arch/riscv/simt/simt_context.hh"
#include "arch/riscv/simt/warp.hh"
#include "base/types.hh"
#include "cpu/exec_context.hh"

namespace gem5
{

namespace RiscvISA
{

/**
 * SIMT Execution Context
 *
 * This class wraps the base ExecContext to provide SIMT-specific
 * functionality. It manages per-lane register access and coordinates
 * with the SimtContext for warp-level operations.
 */
class SimtExecContext
{
  private:
    /** Base execution context */
    ExecContext *baseXc;

    /** SIMT context for mode and warp management */
    SimtContext *simtCtx;

    /** Current warp being executed */
    Warp *currentWarp;

    /** Current lane (thread) index within warp */
    uint32_t currentLane;

  public:
    SimtExecContext(ExecContext *xc, SimtContext *ctx)
        : baseXc(xc), simtCtx(ctx), currentWarp(nullptr), currentLane(0)
    {}

    /** Set current warp and lane for execution */
    void setCurrentWarp(Warp *warp, uint32_t lane)
    {
        currentWarp = warp;
        currentLane = lane;
    }

    /** Get base execution context */
    ExecContext *getBaseXc() const { return baseXc; }

    /** Get SIMT context */
    SimtContext *getSimtContext() const { return simtCtx; }

    /** Get current warp */
    Warp *getCurrentWarp() const { return currentWarp; }

    /** Get current lane index */
    uint32_t getCurrentLane() const { return currentLane; }

    /**
     * Check if current lane is active
     */
    bool isLaneActive() const
    {
        if (!currentWarp) return true;  // Not in SIMT mode
        return currentWarp->isThreadActive(currentLane);
    }

    /**
     * Read integer register for current lane
     */
    uint64_t readIntReg(unsigned regIdx) const
    {
        if (!currentWarp || !simtCtx->isSimtMode()) {
            // Scalar mode - use base context
            return baseXc->getRegOperand(nullptr, regIdx);
        }
        // SIMT mode - read from warp's per-lane registers
        return currentWarp->readIntReg(currentLane, regIdx);
    }

    /**
     * Write integer register for current lane
     */
    void writeIntReg(unsigned regIdx, uint64_t val)
    {
        if (!currentWarp || !simtCtx->isSimtMode()) {
            // Scalar mode - use base context
            baseXc->setRegOperand(nullptr, regIdx, val);
            return;
        }
        // SIMT mode - only write if lane is active
        if (isLaneActive()) {
            currentWarp->writeIntReg(currentLane, regIdx, val);
        }
    }

    /**
     * Get lane ID (thread index within warp)
     */
    uint32_t getLaneId() const
    {
        return currentLane;
    }

    /**
     * Get warp ID
     */
    uint32_t getWarpId() const
    {
        return currentWarp ? currentWarp->getId() : 0;
    }

    /**
     * Get active thread mask
     */
    uint32_t getActiveMask() const
    {
        if (!currentWarp) return 0xFFFFFFFF;
        return static_cast<uint32_t>(currentWarp->getActiveMask().toUint64());
    }

    /**
     * Get global thread ID
     */
    uint32_t getGlobalThreadId() const
    {
        if (!simtCtx || !currentWarp) return 0;

        uint32_t warpId = currentWarp->getId();
        uint32_t warpSize = simtCtx->getWarpSize();
        return warpId * warpSize + currentLane;
    }

    /**
     * Get block ID
     */
    uint32_t getBlockId() const
    {
        return simtCtx ? simtCtx->getBlockId() : 0;
    }

    /**
     * Get block dimensions
     */
    void getBlockDim(uint32_t &x, uint32_t &y, uint32_t &z) const
    {
        if (simtCtx) {
            simtCtx->getBlockDim(x, y, z);
        } else {
            x = y = z = 1;
        }
    }

    /**
     * Get grid dimensions
     */
    void getGridDim(uint32_t &x, uint32_t &y, uint32_t &z) const
    {
        if (simtCtx) {
            simtCtx->getGridDim(x, y, z);
        } else {
            x = y = z = 1;
        }
    }

    /**
     * Vote operations - all/any/uni
     */
    bool voteAll(bool predicate) const
    {
        if (!currentWarp) return predicate;

        uint32_t activeMask = static_cast<uint32_t>(currentWarp->getActiveMask().toUint64());
        uint32_t warpSize = simtCtx ? simtCtx->getWarpSize() : 32;

        // Check if all active threads have predicate true
        for (uint32_t i = 0; i < warpSize; i++) {
            if (activeMask & (1u << i)) {
                // In real implementation, need to collect predicates
                // from all lanes. For now, simplified.
            }
        }
        return predicate;  // Simplified - return own predicate
    }

    bool voteAny(bool predicate) const
    {
        if (!currentWarp) return predicate;
        return predicate;  // Simplified
    }

    bool voteUni(uint64_t value) const
    {
        if (!currentWarp) return true;
        return true;  // Simplified - always uniform in single-lane sim
    }

    /**
     * Shuffle operation - get value from another lane
     */
    uint64_t shuffle(uint64_t value, uint32_t srcLane) const
    {
        if (!currentWarp) return value;

        uint32_t warpSize = simtCtx ? simtCtx->getWarpSize() : 32;
        if (srcLane >= warpSize) {
            return value;  // Out of bounds - return own value
        }

        // In real implementation, would read from srcLane's register
        // For now, simplified
        return value;
    }

    /**
     * Handle branch divergence
     */
    void handleDivergence(Addr reconvPC, uint32_t takenMask)
    {
        if (!currentWarp) return;

        currentWarp->pushDivergence(reconvPC, takenMask);
    }

    /**
     * Handle reconvergence
     */
    bool handleReconvergence(Addr pc)
    {
        if (!currentWarp) return false;

        // Simplified reconvergence - just pop divergence
        return currentWarp->popDivergence();
    }

    /**
     * Barrier synchronization
     */
    void barrier(uint32_t barrierId)
    {
        if (!currentWarp) return;
        currentWarp->arriveAtBarrier();
    }
};

/**
 * SIMT Lane Iterator
 *
 * Helper class for iterating over active lanes in a warp
 * to execute SIMT instructions.
 */
class SimtLaneIterator
{
  private:
    Warp *warp;
    uint32_t warpSize;
    uint32_t currentLane;
    uint32_t activeMask;

  public:
    SimtLaneIterator(Warp *w, uint32_t size)
        : warp(w), warpSize(size), currentLane(0),
          activeMask(w ? static_cast<uint32_t>(w->getActiveMask().toUint64()) : 0xFFFFFFFF)
    {
        // Find first active lane
        while (currentLane < warpSize && !isActive()) {
            currentLane++;
        }
    }

    bool done() const { return currentLane >= warpSize; }

    uint32_t lane() const { return currentLane; }

    bool isActive() const
    {
        return (activeMask & (1u << currentLane)) != 0;
    }

    void next()
    {
        currentLane++;
        while (currentLane < warpSize && !isActive()) {
            currentLane++;
        }
    }
};

/**
 * Execute a SIMT instruction across all active lanes
 *
 * Template function that executes a lambda for each active lane.
 */
template<typename Func>
void executeSimtInstruction(SimtExecContext &ctx, Func &&func)
{
    Warp *warp = ctx.getCurrentWarp();
    SimtContext *simtCtx = ctx.getSimtContext();

    if (!warp || !simtCtx || !simtCtx->isSimtMode()) {
        // Not in SIMT mode - execute once
        func(ctx, 0);
        return;
    }

    uint32_t warpSize = simtCtx->getWarpSize();
    SimtLaneIterator iter(warp, warpSize);

    while (!iter.done()) {
        uint32_t lane = iter.lane();
        ctx.setCurrentWarp(warp, lane);
        func(ctx, lane);
        iter.next();
    }
}

} // namespace RiscvISA
} // namespace gem5

#endif // __ARCH_RISCV_SIMT_EXEC_CONTEXT_HH__
