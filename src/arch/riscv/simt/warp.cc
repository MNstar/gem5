/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT Warp implementation
 */

#include "arch/riscv/simt/warp.hh"

#include "base/logging.hh"

namespace gem5
{

namespace RiscvISA
{

Warp::Warp(uint32_t id, uint32_t size)
    : warpId(id),
      warpSize(size),
      state(WarpState::INACTIVE),
      pc(0),
      activeMask(),
      initialMask(),
      threadRegs(size),
      barrierCount(0),
      barrierTarget(0)
{
}

void
Warp::activateThread(uint32_t tid)
{
    panic_if(tid >= warpSize, "Thread ID %d exceeds warp size %d", tid, warpSize);
    activeMask.set(tid);
}

void
Warp::deactivateThread(uint32_t tid)
{
    panic_if(tid >= warpSize, "Thread ID %d exceeds warp size %d", tid, warpSize);
    activeMask.reset(tid);
}

void
Warp::activateAllThreads()
{
    for (uint32_t i = 0; i < warpSize; ++i) {
        activeMask.set(i);
    }
}

void
Warp::pushDivergence(Addr reconvPC, const ThreadMask<>& takenMask)
{
    panic_if(divergenceStack.size() >= MAX_DIVERGENCE_DEPTH,
             "Divergence stack overflow in warp %d", warpId);

    // Calculate pending mask (threads that didn't take the branch)
    ThreadMask<> pendingMask = activeMask & (~takenMask);

    DivergenceStackEntry entry(reconvPC, activeMask, pendingMask);
    divergenceStack.push(entry);

    // Update active mask to only include threads that took the branch
    activeMask = activeMask & takenMask;
}

bool
Warp::popDivergence()
{
    if (divergenceStack.empty()) {
        return false;
    }

    DivergenceStackEntry& top = divergenceStack.top();

    // Check if there are pending threads to execute
    if (top.pendingMask.any()) {
        // Switch to executing pending threads
        activeMask = top.pendingMask;
        top.pendingMask.resetAll();
        return true;
    }

    // No pending threads, restore to original active mask and pop
    activeMask = top.activeMask;
    divergenceStack.pop();
    return true;
}

Addr
Warp::getReconvergencePC() const
{
    if (divergenceStack.empty()) {
        return 0;
    }
    return divergenceStack.top().reconvergencePC;
}

bool
Warp::handleBranch(Addr takenPC, Addr notTakenPC, const ThreadMask<>& condition)
{
    // Check if all active threads agree on the branch
    ThreadMask<> takenMask = activeMask & condition;
    ThreadMask<> notTakenMask = activeMask & (~condition);

    if (notTakenMask.none()) {
        // All active threads take the branch - no divergence
        pc = takenPC;
        return true;
    }

    if (takenMask.none()) {
        // No active threads take the branch - no divergence
        pc = notTakenPC;
        return true;
    }

    // Divergence detected - push to stack
    // Convention: execute taken path first, then not-taken path
    Addr reconvPC = std::max(takenPC, notTakenPC);

    DivergenceStackEntry entry;
    entry.reconvergencePC = reconvPC;
    entry.activeMask = activeMask;
    entry.pendingMask = notTakenMask;

    divergenceStack.push(entry);

    // Execute taken path first
    activeMask = takenMask;
    pc = takenPC;

    return true;
}

void
Warp::reconverge()
{
    if (divergenceStack.empty()) {
        return;
    }

    DivergenceStackEntry& top = divergenceStack.top();

    // Check if we've reached the reconvergence point
    if (pc == top.reconvergencePC) {
        if (top.pendingMask.any()) {
            // Still have pending threads - execute them
            activeMask = top.pendingMask;
            top.pendingMask.resetAll();
            // Don't pop yet - will pop when these threads reach reconvergence
        } else {
            // All paths have reached reconvergence
            activeMask = top.activeMask;
            divergenceStack.pop();
        }
    }
}

uint64_t
Warp::readIntReg(uint32_t tid, uint32_t regIdx) const
{
    panic_if(tid >= warpSize, "Thread ID %d exceeds warp size %d", tid, warpSize);
    panic_if(regIdx >= 32, "Register index %d exceeds 32", regIdx);
    return threadRegs[tid].intRegs[regIdx];
}

void
Warp::writeIntReg(uint32_t tid, uint32_t regIdx, uint64_t val)
{
    panic_if(tid >= warpSize, "Thread ID %d exceeds warp size %d", tid, warpSize);
    panic_if(regIdx >= 32, "Register index %d exceeds 32", regIdx);
    if (regIdx != 0) {  // x0 is always 0
        threadRegs[tid].intRegs[regIdx] = val;
    }
}

uint64_t
Warp::readFpReg(uint32_t tid, uint32_t regIdx) const
{
    panic_if(tid >= warpSize, "Thread ID %d exceeds warp size %d", tid, warpSize);
    panic_if(regIdx >= 32, "Register index %d exceeds 32", regIdx);
    return threadRegs[tid].fpRegs[regIdx];
}

void
Warp::writeFpReg(uint32_t tid, uint32_t regIdx, uint64_t val)
{
    panic_if(tid >= warpSize, "Thread ID %d exceeds warp size %d", tid, warpSize);
    panic_if(regIdx >= 32, "Register index %d exceeds 32", regIdx);
    threadRegs[tid].fpRegs[regIdx] = val;
}

void
Warp::initBarrier(uint32_t count)
{
    barrierCount = 0;
    barrierTarget = count;
    state = WarpState::BLOCKED;
}

bool
Warp::arriveAtBarrier()
{
    ++barrierCount;
    if (barrierCount >= barrierTarget) {
        state = WarpState::READY;
        return true;  // Barrier released
    }
    return false;
}

void
Warp::resetBarrier()
{
    barrierCount = 0;
    barrierTarget = 0;
}

void
Warp::initialize(Addr startPC, uint32_t numThreads)
{
    pc = startPC;
    state = WarpState::READY;

    // Clear divergence stack
    while (!divergenceStack.empty()) {
        divergenceStack.pop();
    }

    // Activate specified number of threads
    activeMask.resetAll();
    for (uint32_t i = 0; i < numThreads && i < warpSize; ++i) {
        activeMask.set(i);
    }
    initialMask = activeMask;

    // Reset thread registers
    for (uint32_t i = 0; i < warpSize; ++i) {
        threadRegs[i] = ThreadRegState();
    }

    barrierCount = 0;
    barrierTarget = 0;
}

void
Warp::reset()
{
    state = WarpState::INACTIVE;
    pc = 0;
    activeMask.resetAll();
    initialMask.resetAll();

    while (!divergenceStack.empty()) {
        divergenceStack.pop();
    }

    for (uint32_t i = 0; i < warpSize; ++i) {
        threadRegs[i] = ThreadRegState();
    }

    barrierCount = 0;
    barrierTarget = 0;
}

} // namespace RiscvISA
} // namespace gem5
