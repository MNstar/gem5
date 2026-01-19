/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * GPU Execution Context implementation
 */

#include "gpu/simt/gpu_exec_context.hh"
#include "gpu/simt/gpu.hh"
#include "gpu/simt/streaming_multiprocessor.hh"
#include "base/trace.hh"
#include "debug/SimtGpuCore.hh"

namespace gem5 {
namespace simt {

GPUExecContext::GPUExecContext(GPU* _gpu)
    : gpu(_gpu),
      currentKernel(nullptr),
      currentBlock(nullptr),
      currentWarp(nullptr),
      currentLane(0),
      nextKernelId(1)
{
    DPRINTF(SimtGpuCore, "GPUExecContext created\n");
}

GPUExecContext::~GPUExecContext()
{
}

uint64_t
GPUExecContext::launchKernel(Addr kernelPC, uint32_t numThreads,
                              uint32_t blockDimX, uint32_t blockDimY,
                              uint32_t blockDimZ, uint32_t sharedMemSize)
{
    auto kernel = std::make_unique<GPUKernelState>(nextKernelId++);
    kernel->kernelPC = kernelPC;
    kernel->blockDimX = blockDimX;
    kernel->blockDimY = blockDimY;
    kernel->blockDimZ = blockDimZ;
    kernel->sharedMemSize = sharedMemSize;
    
    uint32_t threadsPerBlock = blockDimX * blockDimY * blockDimZ;
    uint32_t numBlocks = (numThreads + threadsPerBlock - 1) / threadsPerBlock;
    
    // Calculate grid dimensions (1D grid for simplicity)
    kernel->gridDimX = numBlocks;
    kernel->gridDimY = 1;
    kernel->gridDimZ = 1;
    kernel->totalBlocks = numBlocks;
    
    kernel->startTick = curTick();
    
    DPRINTF(SimtGpuCore, "Launching kernel %lu: %u threads, %u blocks "
            "(%ux%ux%u threads/block)\n",
            kernel->kernelId, numThreads, numBlocks,
            blockDimX, blockDimY, blockDimZ);
    
    // Create thread blocks
    createBlocksForKernel(kernel.get());
    
    // Set as current kernel
    currentKernel = kernel.get();
    
    uint64_t id = kernel->kernelId;
    activeKernels.push_back(std::move(kernel));
    
    // Schedule blocks to SMs
    scheduleBlocksToSMs(currentKernel);
    
    return id;
}

void
GPUExecContext::createBlocksForKernel(GPUKernelState* kernel)
{
    uint32_t warpSize = gpu ? gpu->getWarpSize() : 32;
    uint32_t blockIdx = 0;
    
    for (uint32_t gz = 0; gz < kernel->gridDimZ; gz++) {
        for (uint32_t gy = 0; gy < kernel->gridDimY; gy++) {
            for (uint32_t gx = 0; gx < kernel->gridDimX; gx++) {
                auto block = std::make_unique<GPUBlockState>(
                    blockIdx,
                    kernel->blockDimX, kernel->blockDimY, kernel->blockDimZ,
                    kernel->sharedMemSize
                );
                block->blockIdX = gx;
                block->blockIdY = gy;
                block->blockIdZ = gz;
                
                // Create warps for this block
                uint32_t threadsPerBlock = block->threadsPerBlock();
                uint32_t numWarps = (threadsPerBlock + warpSize - 1) / warpSize;
                block->totalWarps = numWarps;
                
                uint32_t threadOffset = blockIdx * threadsPerBlock;
                
                for (uint32_t w = 0; w < numWarps; w++) {
                    auto warp = std::make_unique<GPUWarpState>(w, warpSize);
                    warp->block = nullptr; // Will be set later
                    
                    uint32_t startThread = w * warpSize;
                    uint32_t numThreadsInWarp = std::min(warpSize,
                        threadsPerBlock - startThread);
                    
                    warp->initThreads(threadOffset + startThread,
                                      numThreadsInWarp, kernel->kernelPC);
                    
                    // Set thread positions in block
                    for (uint32_t t = 0; t < numThreadsInWarp; t++) {
                        uint32_t localId = startThread + t;
                        warp->threads[t].blockId = blockIdx;
                        warp->threads[t].threadIdX = localId % kernel->blockDimX;
                        warp->threads[t].threadIdY = (localId / kernel->blockDimX) % kernel->blockDimY;
                        warp->threads[t].threadIdZ = localId / (kernel->blockDimX * kernel->blockDimY);
                    }
                    
                    block->warps.push_back(std::move(warp));
                }
                
                kernel->blocks.push_back(std::move(block));
                blockIdx++;
            }
        }
    }
    
    DPRINTF(SimtGpuCore, "Created %lu blocks for kernel %lu\n",
            kernel->blocks.size(), kernel->kernelId);
}

void
GPUExecContext::scheduleBlocksToSMs(GPUKernelState* kernel)
{
    // Simple round-robin scheduling to SMs
    uint32_t numSMs = gpu ? gpu->getNumSMs() : 1;
    uint32_t smIdx = 0;
    
    for (auto& block : kernel->blocks) {
        // For now, just assign sequentially
        // In real implementation, would check SM capacity
        block->assignedSM = nullptr; // Placeholder
        smIdx = (smIdx + 1) % numSMs;
    }
    
    // Set first block as current
    if (!kernel->blocks.empty()) {
        currentBlock = kernel->blocks[0].get();
        if (!currentBlock->warps.empty()) {
            currentWarp = currentBlock->warps[0].get();
            currentLane = 0;
        }
    }
}

void
GPUExecContext::syncKernel(uint64_t kernelId)
{
    // Find the kernel
    for (auto& kernel : activeKernels) {
        if (kernel->kernelId == kernelId) {
            // Mark as complete
            kernel->completed = true;
            kernel->endTick = curTick();
            
            DPRINTF(SimtGpuCore, "Kernel %lu completed in %lu ticks\n",
                    kernelId, kernel->endTick - kernel->startTick);
            break;
        }
    }
    
    // Clear current state
    currentKernel = nullptr;
    currentBlock = nullptr;
    currentWarp = nullptr;
}

bool
GPUExecContext::isKernelComplete(uint64_t kernelId) const
{
    for (const auto& kernel : activeKernels) {
        if (kernel->kernelId == kernelId) {
            return kernel->completed;
        }
    }
    return true; // Not found = complete
}

void
GPUExecContext::tick()
{
    if (!currentKernel) return;
    
    // Execute warps from current block
    if (currentBlock) {
        for (auto& warp : currentBlock->warps) {
            if (warp->state == GPUWarpState::READY) {
                executeWarp(warp.get());
            }
        }
    }
}

void
GPUExecContext::executeWarp(GPUWarpState* warp)
{
    // Execute one instruction for the warp
    // In real implementation, would decode and execute instruction
    warp->pc += 4;
}

uint32_t
GPUExecContext::getThreadId(uint32_t warpId, uint32_t laneId) const
{
    if (currentBlock && warpId < currentBlock->warps.size()) {
        auto& warp = currentBlock->warps[warpId];
        if (laneId < warp->threads.size()) {
            return warp->threads[laneId].threadId;
        }
    }
    return 0;
}

uint32_t
GPUExecContext::getLaneId() const
{
    return currentLane;
}

uint32_t
GPUExecContext::getWarpId() const
{
    return currentWarp ? currentWarp->warpId : 0;
}

uint32_t
GPUExecContext::getBlockId() const
{
    return currentBlock ? currentBlock->blockId : 0;
}

uint64_t
GPUExecContext::getActiveMask() const
{
    return currentWarp ? currentWarp->activeMask : 0xFFFFFFFF;
}

uint32_t
GPUExecContext::getBlockDimX() const
{
    return currentBlock ? currentBlock->blockDimX : 1;
}

uint32_t
GPUExecContext::getBlockDimY() const
{
    return currentBlock ? currentBlock->blockDimY : 1;
}

uint32_t
GPUExecContext::getBlockDimZ() const
{
    return currentBlock ? currentBlock->blockDimZ : 1;
}

uint32_t
GPUExecContext::getGridDimX() const
{
    return currentKernel ? currentKernel->gridDimX : 1;
}

uint32_t
GPUExecContext::getGridDimY() const
{
    return currentKernel ? currentKernel->gridDimY : 1;
}

uint32_t
GPUExecContext::getGridDimZ() const
{
    return currentKernel ? currentKernel->gridDimZ : 1;
}

bool
GPUExecContext::voteAll(uint64_t mask, bool predicate)
{
    // In warp, all active threads must have predicate true
    if (!currentWarp) return predicate;
    
    uint64_t activeMask = currentWarp->activeMask & mask;
    // All active lanes vote, result is AND of all
    return predicate; // Simplified for single-thread simulation
}

bool
GPUExecContext::voteAny(uint64_t mask, bool predicate)
{
    if (!currentWarp) return predicate;
    return predicate; // Simplified
}

bool
GPUExecContext::voteUni(uint64_t mask, bool predicate)
{
    if (!currentWarp) return true;
    return true; // Simplified - all threads uniform in single-thread mode
}

uint64_t
GPUExecContext::ballot(uint64_t mask, bool predicate)
{
    if (!currentWarp) return predicate ? mask : 0;
    return predicate ? currentWarp->activeMask : 0;
}

uint64_t
GPUExecContext::shuffle(uint64_t value, uint32_t srcLane)
{
    if (!currentWarp || srcLane >= currentWarp->threads.size()) {
        return value;
    }
    // In real implementation, would get value from srcLane
    return value;
}

uint64_t
GPUExecContext::shuffleUp(uint64_t value, uint32_t delta)
{
    if (!currentWarp) return value;
    uint32_t srcLane = currentLane >= delta ? currentLane - delta : currentLane;
    return shuffle(value, srcLane);
}

uint64_t
GPUExecContext::shuffleDown(uint64_t value, uint32_t delta)
{
    if (!currentWarp) return value;
    uint32_t warpSize = currentWarp->warpSize;
    uint32_t srcLane = currentLane + delta < warpSize ? currentLane + delta : currentLane;
    return shuffle(value, srcLane);
}

uint64_t
GPUExecContext::shuffleXor(uint64_t value, uint32_t laneMask)
{
    if (!currentWarp) return value;
    uint32_t srcLane = currentLane ^ laneMask;
    return shuffle(value, srcLane);
}

void
GPUExecContext::barrier(uint32_t barrierId)
{
    if (!currentWarp || !currentBlock) return;
    
    handleBarrier(currentWarp, barrierId);
}

void
GPUExecContext::handleBarrier(GPUWarpState* warp, uint32_t barrierId)
{
    warp->state = GPUWarpState::WAITING_BARRIER;
    warp->barrierId = barrierId;
    
    currentBlock->warpsAtBarrier++;
    
    // Check if all warps have reached the barrier
    if (currentBlock->warpsAtBarrier >= currentBlock->totalWarps) {
        // Release all warps
        for (auto& w : currentBlock->warps) {
            if (w->state == GPUWarpState::WAITING_BARRIER &&
                w->barrierId == barrierId) {
                w->state = GPUWarpState::READY;
            }
        }
        currentBlock->warpsAtBarrier = 0;
        
        DPRINTF(SimtGpuCore, "Block %u: barrier %u released\n",
                currentBlock->blockId, barrierId);
    }
}

uint8_t
GPUExecContext::readSharedByte(Addr offset)
{
    if (!currentBlock) return 0;
    return currentBlock->readShared<uint8_t>(offset);
}

void
GPUExecContext::writeSharedByte(Addr offset, uint8_t value)
{
    if (!currentBlock) return;
    currentBlock->writeShared<uint8_t>(offset, value);
}

uint32_t
GPUExecContext::readSharedWord(Addr offset)
{
    if (!currentBlock) return 0;
    return currentBlock->readShared<uint32_t>(offset);
}

void
GPUExecContext::writeSharedWord(Addr offset, uint32_t value)
{
    if (!currentBlock) return;
    currentBlock->writeShared<uint32_t>(offset, value);
}

void
GPUExecContext::diverge(uint64_t takenMask, Addr reconvPC)
{
    if (!currentWarp) return;
    
    GPUWarpState::DivergenceEntry entry;
    entry.reconvergencePC = reconvPC;
    entry.activeMask = currentWarp->activeMask & ~takenMask;
    entry.pendingMask = takenMask;
    
    currentWarp->divergenceStack.push_back(entry);
    currentWarp->activeMask = takenMask;
    
    DPRINTF(SimtGpuCore, "Warp %u diverged: taken=0x%lx, reconvPC=0x%lx\n",
            currentWarp->warpId, takenMask, reconvPC);
}

void
GPUExecContext::join()
{
    if (!currentWarp || currentWarp->divergenceStack.empty()) return;
    
    auto& entry = currentWarp->divergenceStack.back();
    currentWarp->activeMask = entry.activeMask | entry.pendingMask;
    currentWarp->divergenceStack.pop_back();
    
    DPRINTF(SimtGpuCore, "Warp %u joined: activeMask=0x%lx\n",
            currentWarp->warpId, currentWarp->activeMask);
}

void
GPUExecContext::checkBlockCompletion(GPUBlockState* block)
{
    bool allComplete = true;
    for (auto& warp : block->warps) {
        if (warp->state != GPUWarpState::COMPLETED) {
            allComplete = false;
            break;
        }
    }
    
    if (allComplete) {
        block->completed = true;
        DPRINTF(SimtGpuCore, "Block %u completed\n", block->blockId);
    }
}

void
GPUExecContext::checkKernelCompletion(GPUKernelState* kernel)
{
    uint32_t completed = 0;
    for (auto& block : kernel->blocks) {
        if (block->completed) {
            completed++;
        }
    }
    
    kernel->blocksCompleted = completed;
    
    if (completed >= kernel->totalBlocks) {
        kernel->completed = true;
        kernel->endTick = curTick();
        DPRINTF(SimtGpuCore, "Kernel %lu completed\n", kernel->kernelId);
    }
}

} // namespace simt
} // namespace gem5
