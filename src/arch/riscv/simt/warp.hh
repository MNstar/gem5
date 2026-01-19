/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT (Single Instruction Multiple Threads) support for RISC-V
 * Inspired by Ventus GPGPU and NVIDIA CUDA execution model
 */

#ifndef __ARCH_RISCV_SIMT_WARP_HH__
#define __ARCH_RISCV_SIMT_WARP_HH__

#include <bitset>
#include <stack>
#include <vector>

#include "base/types.hh"
#include "arch/riscv/pcstate.hh"

namespace gem5
{

namespace RiscvISA
{

// Default warp size (number of threads per warp)
constexpr uint32_t DEFAULT_WARP_SIZE = 32;

// Maximum number of warps per SM/core
constexpr uint32_t MAX_WARPS_PER_CORE = 64;

// Maximum divergence stack depth
constexpr uint32_t MAX_DIVERGENCE_DEPTH = 32;

/**
 * Thread execution mask - tracks which threads are active
 */
template<uint32_t WarpSize = DEFAULT_WARP_SIZE>
class ThreadMask
{
  private:
    std::bitset<WarpSize> mask;

  public:
    ThreadMask() : mask(0) {}
    ThreadMask(uint64_t m) : mask(m) {}

    void set(uint32_t idx) { mask.set(idx); }
    void reset(uint32_t idx) { mask.reset(idx); }
    void setAll() { mask.set(); }
    void resetAll() { mask.reset(); }

    bool test(uint32_t idx) const { return mask.test(idx); }
    bool any() const { return mask.any(); }
    bool all() const { return mask.all(); }
    bool none() const { return mask.none(); }
    size_t count() const { return mask.count(); }

    ThreadMask operator&(const ThreadMask& other) const {
        ThreadMask result;
        result.mask = mask & other.mask;
        return result;
    }

    ThreadMask operator|(const ThreadMask& other) const {
        ThreadMask result;
        result.mask = mask | other.mask;
        return result;
    }

    ThreadMask operator~() const {
        ThreadMask result;
        result.mask = ~mask;
        return result;
    }

    ThreadMask& operator&=(const ThreadMask& other) {
        mask &= other.mask;
        return *this;
    }

    ThreadMask& operator|=(const ThreadMask& other) {
        mask |= other.mask;
        return *this;
    }

    uint64_t toUint64() const {
        static_assert(WarpSize <= 64, "WarpSize must be <= 64 for uint64 conversion");
        return mask.to_ullong();
    }

    void fromUint64(uint64_t val) {
        mask = std::bitset<WarpSize>(val);
    }
};

/**
 * Divergence stack entry for handling branch divergence
 */
struct DivergenceStackEntry
{
    Addr reconvergencePC;           // PC where threads reconverge
    ThreadMask<> activeMask;        // Active threads at this point
    ThreadMask<> pendingMask;       // Threads waiting to execute else branch
    bool isLoop;                    // True if this is a loop divergence

    DivergenceStackEntry()
        : reconvergencePC(0), activeMask(), pendingMask(), isLoop(false) {}

    DivergenceStackEntry(Addr reconv, ThreadMask<> active, ThreadMask<> pending, bool loop = false)
        : reconvergencePC(reconv), activeMask(active), pendingMask(pending), isLoop(loop) {}
};

/**
 * Warp state enumeration
 */
enum class WarpState
{
    INACTIVE,       // Warp is not running
    READY,          // Warp is ready to execute
    RUNNING,        // Warp is currently executing
    WAITING,        // Warp is waiting (e.g., for memory)
    BLOCKED,        // Warp is blocked on a barrier
    COMPLETED       // Warp has finished execution
};

/**
 * Per-thread register state (simplified for now)
 */
struct ThreadRegState
{
    std::vector<uint64_t> intRegs;      // Integer registers
    std::vector<uint64_t> fpRegs;       // Floating-point registers

    ThreadRegState() : intRegs(32, 0), fpRegs(32, 0) {}
};

/**
 * Warp - represents a group of threads executing in SIMT fashion
 */
class Warp
{
  private:
    uint32_t warpId;                    // Unique warp identifier
    uint32_t warpSize;                  // Number of threads in this warp
    WarpState state;                    // Current warp state

    Addr pc;                            // Shared program counter
    ThreadMask<> activeMask;            // Currently active threads
    ThreadMask<> initialMask;           // Initial thread mask (for reconvergence)

    // Divergence handling stack
    std::stack<DivergenceStackEntry> divergenceStack;

    // Per-thread register state
    std::vector<ThreadRegState> threadRegs;

    // Barrier state
    uint32_t barrierCount;
    uint32_t barrierTarget;

  public:
    Warp(uint32_t id, uint32_t size = DEFAULT_WARP_SIZE);

    // Getters
    uint32_t getId() const { return warpId; }
    uint32_t getSize() const { return warpSize; }
    WarpState getState() const { return state; }
    Addr getPC() const { return pc; }
    const ThreadMask<>& getActiveMask() const { return activeMask; }
    uint32_t getActiveCount() const { return activeMask.count(); }
    bool isActive() const { return state == WarpState::READY || state == WarpState::RUNNING; }

    // Setters
    void setPC(Addr newPC) { pc = newPC; }
    void setState(WarpState newState) { state = newState; }
    void setActiveMask(const ThreadMask<>& mask) { activeMask = mask; }

    // Thread activation
    void activateThread(uint32_t tid);
    void deactivateThread(uint32_t tid);
    void activateAllThreads();
    bool isThreadActive(uint32_t tid) const { return activeMask.test(tid); }

    // Divergence handling
    void pushDivergence(Addr reconvPC, const ThreadMask<>& takenMask);
    bool popDivergence();
    bool hasDivergence() const { return !divergenceStack.empty(); }
    Addr getReconvergencePC() const;

    // Handle branch divergence - returns true if warp should continue
    bool handleBranch(Addr takenPC, Addr notTakenPC, const ThreadMask<>& condition);

    // Reconverge threads at current PC
    void reconverge();

    // Register access (per-thread)
    uint64_t readIntReg(uint32_t tid, uint32_t regIdx) const;
    void writeIntReg(uint32_t tid, uint32_t regIdx, uint64_t val);
    uint64_t readFpReg(uint32_t tid, uint32_t regIdx) const;
    void writeFpReg(uint32_t tid, uint32_t regIdx, uint64_t val);

    // Barrier operations
    void initBarrier(uint32_t count);
    bool arriveAtBarrier();
    void resetBarrier();

    // Initialize warp for execution
    void initialize(Addr startPC, uint32_t numThreads);

    // Reset warp state
    void reset();
};

} // namespace RiscvISA
} // namespace gem5

#endif // __ARCH_RISCV_SIMT_WARP_HH__
