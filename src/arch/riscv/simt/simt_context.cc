/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT Execution Context implementation
 */

#include "arch/riscv/simt/simt_context.hh"

#include "base/logging.hh"

namespace gem5
{

namespace RiscvISA
{

SimtContext::SimtContext()
    : mode(ExecutionMode::SCALAR),
      config(),
      scheduler(std::make_unique<WarpScheduler>(
          config.maxWarps, config.warpSize, config.schedPolicy)),
      currentWarp(nullptr),
      currentLaneId(0),
      blockId(0),
      blockDimX(1), blockDimY(1), blockDimZ(1),
      gridDimX(1), gridDimY(1), gridDimZ(1),
      sharedMemBase(0x10000000)  // Default shared memory base
{
    savedScalarContext.valid = false;
    sharedMemory.resize(config.sharedMemSize, 0);
}

SimtContext::SimtContext(const SimtConfig& cfg)
    : mode(ExecutionMode::SCALAR),
      config(cfg),
      scheduler(std::make_unique<WarpScheduler>(
          cfg.maxWarps, cfg.warpSize, cfg.schedPolicy)),
      currentWarp(nullptr),
      currentLaneId(0),
      blockId(0),
      blockDimX(1), blockDimY(1), blockDimZ(1),
      gridDimX(1), gridDimY(1), gridDimZ(1),
      sharedMemBase(0x10000000)
{
    savedScalarContext.valid = false;
    sharedMemory.resize(cfg.sharedMemSize, 0);
}

void
SimtContext::enterSimtMode(Addr kernelPC, uint32_t numThreads)
{
    if (mode == ExecutionMode::SIMT) {
        warn("Already in SIMT mode");
        return;
    }

    mode = ExecutionMode::SIMT;

    // Calculate number of warps needed
    uint32_t numWarps = (numThreads + config.warpSize - 1) / config.warpSize;

    // Create warps
    for (uint32_t w = 0; w < numWarps; ++w) {
        uint32_t threadsInWarp = std::min(config.warpSize,
                                          numThreads - w * config.warpSize);
        Warp* warp = scheduler->createWarp(kernelPC, threadsInWarp);
        if (!warp) {
            panic("Failed to create warp %d", w);
        }
    }

    // Select first warp
    currentWarp = scheduler->selectNextWarp();
    currentLaneId = 0;

    inform("Entered SIMT mode: %d threads, %d warps", numThreads, numWarps);
}

void
SimtContext::exitSimtMode()
{
    if (mode != ExecutionMode::SIMT) {
        warn("Not in SIMT mode");
        return;
    }

    // Release all warps
    scheduler->reset();
    currentWarp = nullptr;
    currentLaneId = 0;

    mode = ExecutionMode::SCALAR;
    inform("Exited SIMT mode");
}

void
SimtContext::enterRvvMode()
{
    if (mode == ExecutionMode::SIMT) {
        warn("Cannot enter RVV mode while in SIMT mode");
        return;
    }
    mode = ExecutionMode::RVV;
}

void
SimtContext::exitRvvMode()
{
    if (mode != ExecutionMode::RVV) {
        warn("Not in RVV mode");
        return;
    }
    mode = ExecutionMode::SCALAR;
}

void
SimtContext::saveScalarContext(Addr pc, const std::vector<uint64_t>& intRegs,
                               const std::vector<uint64_t>& fpRegs)
{
    savedScalarContext.pc = pc;
    savedScalarContext.intRegs = intRegs;
    savedScalarContext.fpRegs = fpRegs;
    savedScalarContext.valid = true;
}

bool
SimtContext::restoreScalarContext(Addr& pc, std::vector<uint64_t>& intRegs,
                                  std::vector<uint64_t>& fpRegs)
{
    if (!savedScalarContext.valid) {
        return false;
    }

    pc = savedScalarContext.pc;
    intRegs = savedScalarContext.intRegs;
    fpRegs = savedScalarContext.fpRegs;
    savedScalarContext.valid = false;
    return true;
}

void
SimtContext::setBlockConfig(uint32_t bId, uint32_t dimX, uint32_t dimY, uint32_t dimZ)
{
    blockId = bId;
    blockDimX = dimX;
    blockDimY = dimY;
    blockDimZ = dimZ;
}

void
SimtContext::setGridConfig(uint32_t dimX, uint32_t dimY, uint32_t dimZ)
{
    gridDimX = dimX;
    gridDimY = dimY;
    gridDimZ = dimZ;
}

uint32_t
SimtContext::getGlobalThreadId(uint32_t laneId) const
{
    if (!currentWarp) {
        return laneId;
    }

    uint32_t warpId = currentWarp->getId();
    uint32_t localThreadId = warpId * config.warpSize + laneId;
    uint32_t threadsPerBlock = blockDimX * blockDimY * blockDimZ;

    return blockId * threadsPerBlock + localThreadId;
}

uint8_t
SimtContext::readSharedMem(Addr offset) const
{
    if (offset >= sharedMemory.size()) {
        warn("Shared memory read out of bounds: 0x%lx", offset);
        return 0;
    }
    return sharedMemory[offset];
}

void
SimtContext::writeSharedMem(Addr offset, uint8_t val)
{
    if (offset >= sharedMemory.size()) {
        warn("Shared memory write out of bounds: 0x%lx", offset);
        return;
    }
    sharedMemory[offset] = val;
}

uint64_t
SimtContext::readSimtCSR(uint32_t csrIdx) const
{
    switch (csrIdx) {
        case CSR_SIMT_MODE:
            return static_cast<uint64_t>(mode);
        case CSR_SIMT_WARP_ID:
            return currentWarp ? currentWarp->getId() : 0;
        case CSR_SIMT_LANE_ID:
            return currentLaneId;
        case CSR_SIMT_WARP_SIZE:
            return config.warpSize;
        case CSR_SIMT_ACTIVE_MASK:
            return currentWarp ? currentWarp->getActiveMask().toUint64() : 0;
        case CSR_SIMT_RECONV_PC:
            return currentWarp ? currentWarp->getReconvergencePC() : 0;
        case CSR_SIMT_NUM_THREADS:
            return blockDimX * blockDimY * blockDimZ;
        case CSR_SIMT_BLOCK_ID:
            return blockId;
        case CSR_SIMT_BLOCK_DIM:
            return (static_cast<uint64_t>(blockDimZ) << 32) |
                   (static_cast<uint64_t>(blockDimY) << 16) |
                   blockDimX;
        case CSR_SIMT_GRID_DIM:
            return (static_cast<uint64_t>(gridDimZ) << 32) |
                   (static_cast<uint64_t>(gridDimY) << 16) |
                   gridDimX;
        case CSR_SIMT_SHARED_BASE:
            return sharedMemBase;
        case CSR_SIMT_SHARED_SIZE:
            return config.sharedMemSize;
        default:
            warn("Unknown SIMT CSR read: 0x%x", csrIdx);
            return 0;
    }
}

void
SimtContext::writeSimtCSR(uint32_t csrIdx, uint64_t val)
{
    switch (csrIdx) {
        case CSR_SIMT_MODE:
            // Mode switching should be done through enter/exit functions
            warn("Direct write to CSR_SIMT_MODE not recommended");
            break;
        case CSR_SIMT_ACTIVE_MASK:
            if (currentWarp) {
                ThreadMask<> mask;
                mask.fromUint64(val);
                currentWarp->setActiveMask(mask);
            }
            break;
        case CSR_SIMT_DIVERGE:
            if (currentWarp) {
                // Value is the reconvergence PC
                ThreadMask<> takenMask;
                takenMask.fromUint64(val >> 32);  // Upper 32 bits: taken mask
                Addr reconvPC = val & 0xFFFFFFFF;  // Lower 32 bits: reconv PC
                currentWarp->pushDivergence(reconvPC, takenMask);
            }
            break;
        case CSR_SIMT_RECONVERGE:
            if (currentWarp) {
                currentWarp->popDivergence();
            }
            break;
        case CSR_SIMT_BARRIER:
            if (currentWarp) {
                currentWarp->initBarrier(val);
            }
            break;
        case CSR_SIMT_BLOCK_ID:
            blockId = val;
            break;
        case CSR_SIMT_BLOCK_DIM:
            blockDimX = val & 0xFFFF;
            blockDimY = (val >> 16) & 0xFFFF;
            blockDimZ = (val >> 32) & 0xFFFF;
            break;
        case CSR_SIMT_GRID_DIM:
            gridDimX = val & 0xFFFF;
            gridDimY = (val >> 16) & 0xFFFF;
            gridDimZ = (val >> 32) & 0xFFFF;
            break;
        case CSR_SIMT_SHARED_BASE:
            sharedMemBase = val;
            break;
        default:
            warn("Unknown SIMT CSR write: 0x%x = 0x%lx", csrIdx, val);
            break;
    }
}

void
SimtContext::setConfig(const SimtConfig& cfg)
{
    config = cfg;
    scheduler = std::make_unique<WarpScheduler>(
        cfg.maxWarps, cfg.warpSize, cfg.schedPolicy);
    sharedMemory.resize(cfg.sharedMemSize, 0);
}

void
SimtContext::reset()
{
    mode = ExecutionMode::SCALAR;
    scheduler->reset();
    currentWarp = nullptr;
    currentLaneId = 0;
    savedScalarContext.valid = false;

    blockId = 0;
    blockDimX = blockDimY = blockDimZ = 1;
    gridDimX = gridDimY = gridDimZ = 1;

    std::fill(sharedMemory.begin(), sharedMemory.end(), 0);
}

} // namespace RiscvISA
} // namespace gem5
