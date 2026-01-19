/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT Execution Context - manages SIMT/Scalar mode switching
 */

#ifndef __ARCH_RISCV_SIMT_SIMT_CONTEXT_HH__
#define __ARCH_RISCV_SIMT_SIMT_CONTEXT_HH__

#include <memory>

#include "arch/riscv/simt/warp.hh"
#include "arch/riscv/simt/warp_scheduler.hh"
#include "base/types.hh"

namespace gem5
{

namespace RiscvISA
{

/**
 * Execution mode
 */
enum class ExecutionMode
{
    SCALAR,     // Normal RISC-V scalar execution
    SIMT,       // SIMT execution mode
    RVV         // RVV vector execution mode
};

/**
 * SIMT configuration
 */
struct SimtConfig
{
    uint32_t warpSize = DEFAULT_WARP_SIZE;
    uint32_t maxWarps = MAX_WARPS_PER_CORE;
    uint32_t stackSize = 1024;              // Per-thread stack size
    uint32_t sharedMemSize = 48 * 1024;     // Shared memory size (48KB default)
    WarpSchedulePolicy schedPolicy = WarpSchedulePolicy::ROUND_ROBIN;
};

/**
 * SIMT CSR indices (custom CSRs for SIMT control)
 * Using custom CSR space: 0x800-0x8FF (Machine Custom Read/Write)
 */
enum SimtCSR
{
    // SIMT control CSRs (0x800 - 0x80F)
    CSR_SIMT_MODE      = 0x800,    // SIMT mode control (0=scalar, 1=SIMT)
    CSR_SIMT_WARP_ID   = 0x801,    // Current warp ID
    CSR_SIMT_LANE_ID   = 0x802,    // Current lane/thread ID within warp
    CSR_SIMT_WARP_SIZE = 0x803,    // Warp size
    CSR_SIMT_ACTIVE_MASK = 0x804,  // Active thread mask

    // Divergence control CSRs (0x810 - 0x81F)
    CSR_SIMT_DIVERGE   = 0x810,    // Push divergence
    CSR_SIMT_RECONVERGE = 0x811,   // Pop/reconverge
    CSR_SIMT_RECONV_PC = 0x812,    // Reconvergence PC

    // Barrier CSRs (0x820 - 0x82F)
    CSR_SIMT_BARRIER   = 0x820,    // Barrier synchronization
    CSR_SIMT_BAR_COUNT = 0x821,    // Barrier count

    // Thread configuration (0x830 - 0x83F)
    CSR_SIMT_NUM_THREADS = 0x830,  // Number of threads in kernel
    CSR_SIMT_BLOCK_ID    = 0x831,  // Thread block ID
    CSR_SIMT_BLOCK_DIM   = 0x832,  // Thread block dimensions
    CSR_SIMT_GRID_DIM    = 0x833,  // Grid dimensions

    // Memory (0x840 - 0x84F)
    CSR_SIMT_SHARED_BASE = 0x840,  // Shared memory base address
    CSR_SIMT_SHARED_SIZE = 0x841,  // Shared memory size
};

/**
 * SimtContext - manages SIMT execution state for a core
 */
class SimtContext
{
  private:
    ExecutionMode mode;
    SimtConfig config;
    std::unique_ptr<WarpScheduler> scheduler;

    // Current execution state
    Warp* currentWarp;
    uint32_t currentLaneId;

    // Saved scalar context for mode switching
    struct ScalarContext {
        Addr pc;
        std::vector<uint64_t> intRegs;
        std::vector<uint64_t> fpRegs;
        bool valid;
    } savedScalarContext;

    // Thread block information
    uint32_t blockId;
    uint32_t blockDimX, blockDimY, blockDimZ;
    uint32_t gridDimX, gridDimY, gridDimZ;

    // Shared memory
    std::vector<uint8_t> sharedMemory;
    Addr sharedMemBase;

  public:
    SimtContext();
    explicit SimtContext(const SimtConfig& cfg);
    ~SimtContext() = default;

    // Mode management
    ExecutionMode getMode() const { return mode; }
    bool isSimtMode() const { return mode == ExecutionMode::SIMT; }
    bool isScalarMode() const { return mode == ExecutionMode::SCALAR; }
    bool isRvvMode() const { return mode == ExecutionMode::RVV; }

    // Mode switching
    void enterSimtMode(Addr kernelPC, uint32_t numThreads);
    void exitSimtMode();
    void enterRvvMode();
    void exitRvvMode();

    // Save/restore scalar context
    void saveScalarContext(Addr pc, const std::vector<uint64_t>& intRegs,
                           const std::vector<uint64_t>& fpRegs);
    bool restoreScalarContext(Addr& pc, std::vector<uint64_t>& intRegs,
                              std::vector<uint64_t>& fpRegs);

    // Warp access
    WarpScheduler* getScheduler() { return scheduler.get(); }
    Warp* getCurrentWarp() { return currentWarp; }
    void setCurrentWarp(Warp* warp) { currentWarp = warp; }

    uint32_t getCurrentLaneId() const { return currentLaneId; }
    void setCurrentLaneId(uint32_t lid) { currentLaneId = lid; }

    // Thread block configuration
    void setBlockConfig(uint32_t bId, uint32_t dimX, uint32_t dimY, uint32_t dimZ);
    void setGridConfig(uint32_t dimX, uint32_t dimY, uint32_t dimZ);
    uint32_t getBlockId() const { return blockId; }
    uint32_t getBlockDimX() const { return blockDimX; }
    uint32_t getBlockDimY() const { return blockDimY; }
    uint32_t getBlockDimZ() const { return blockDimZ; }
    uint32_t getGridDimX() const { return gridDimX; }
    uint32_t getGridDimY() const { return gridDimY; }
    uint32_t getGridDimZ() const { return gridDimZ; }

    // Helper methods for dimension queries
    void getBlockDim(uint32_t &x, uint32_t &y, uint32_t &z) const {
        x = blockDimX; y = blockDimY; z = blockDimZ;
    }
    void getGridDim(uint32_t &x, uint32_t &y, uint32_t &z) const {
        x = gridDimX; y = gridDimY; z = gridDimZ;
    }

    // Warp size
    uint32_t getWarpSize() const { return config.warpSize; }

    // Global thread ID calculation
    uint32_t getGlobalThreadId(uint32_t laneId) const;

    // Shared memory access
    Addr getSharedMemBase() const { return sharedMemBase; }
    uint32_t getSharedMemSize() const { return config.sharedMemSize; }
    uint8_t readSharedMem(Addr offset) const;
    void writeSharedMem(Addr offset, uint8_t val);

    template<typename T>
    T readSharedMem(Addr offset) const {
        T val = 0;
        for (size_t i = 0; i < sizeof(T); ++i) {
            val |= static_cast<T>(readSharedMem(offset + i)) << (i * 8);
        }
        return val;
    }

    template<typename T>
    void writeSharedMem(Addr offset, T val) {
        for (size_t i = 0; i < sizeof(T); ++i) {
            writeSharedMem(offset + i, static_cast<uint8_t>(val >> (i * 8)));
        }
    }

    // CSR access
    uint64_t readSimtCSR(uint32_t csrIdx) const;
    void writeSimtCSR(uint32_t csrIdx, uint64_t val);

    // Configuration
    const SimtConfig& getConfig() const { return config; }
    void setConfig(const SimtConfig& cfg);

    // Reset
    void reset();
};

} // namespace RiscvISA
} // namespace gem5

#endif // __ARCH_RISCV_SIMT_SIMT_CONTEXT_HH__
