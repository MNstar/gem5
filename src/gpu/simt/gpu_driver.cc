/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * GPU Driver implementation
 */

#include "gpu/simt/gpu_driver.hh"
#include "gpu/simt/gpu.hh"
#include "gpu/simt/gpu_exec_context.hh"
#include "base/trace.hh"
#include "debug/SimtGpuCore.hh"

namespace gem5 {
namespace simt {

void
GPUDriver::registerGPU(GPU* _gpu)
{
    gpu = _gpu;
    DPRINTF(SimtGpuCore, "GPU registered with driver\n");
}

GPUExecContext*
GPUDriver::getExecContext()
{
    return gpu ? gpu->getExecContext() : nullptr;
}

uint64_t
GPUDriver::launchKernel(Addr kernelPC, uint32_t numThreads,
                        uint32_t blockSize, uint32_t sharedMemSize)
{
    DPRINTF(SimtGpuCore, "GPUDriver: Launching kernel at PC=0x%lx, "
            "%u threads, blockSize=%u\n", kernelPC, numThreads, blockSize);

    inGPUMode = true;
    totalThreads = numThreads;
    currentThreadId = 0;

    // Calculate dimensions
    cachedBlockDimX = blockSize;
    cachedBlockDimY = 1;
    cachedBlockDimZ = 1;
    
    uint32_t numBlocks = (numThreads + blockSize - 1) / blockSize;
    cachedGridDimX = numBlocks;
    cachedGridDimY = 1;
    cachedGridDimZ = 1;

    // Update cached values for thread 0
    updateCachedValues();

    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            currentKernelId = ctx->launchKernel(kernelPC, numThreads,
                                                 blockSize, 1, 1, sharedMemSize);
            return currentKernelId;
        }
    }

    currentKernelId = 1;
    return currentKernelId;
}

void
GPUDriver::syncKernel(uint64_t kernelId)
{
    DPRINTF(SimtGpuCore, "GPUDriver: Sync kernel %lu\n", kernelId);

    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            ctx->syncKernel(kernelId);
        }
    }

    inGPUMode = false;
    currentKernelId = 0;
}

void
GPUDriver::syncAllKernels()
{
    syncKernel(currentKernelId);
}

void
GPUDriver::updateCachedValues()
{
    if (totalThreads == 0) return;

    uint32_t threadsPerBlock = cachedBlockDimX * cachedBlockDimY * cachedBlockDimZ;
    uint32_t warpSize = 32;

    cachedBlockId = currentThreadId / threadsPerBlock;
    uint32_t threadInBlock = currentThreadId % threadsPerBlock;
    cachedWarpId = threadInBlock / warpSize;
    cachedLaneId = threadInBlock % warpSize;
}

uint32_t
GPUDriver::getLaneId() const
{
    return cachedLaneId;
}

uint32_t
GPUDriver::getWarpId() const
{
    return cachedWarpId;
}

uint32_t
GPUDriver::getBlockId() const
{
    return cachedBlockId;
}

uint32_t
GPUDriver::getGlobalThreadId() const
{
    return currentThreadId;
}

uint64_t
GPUDriver::getActiveMask() const
{
    // All threads active in sequential simulation
    return 0xFFFFFFFF;
}

uint32_t
GPUDriver::getBlockDimX() const
{
    return cachedBlockDimX;
}

uint32_t
GPUDriver::getBlockDimY() const
{
    return cachedBlockDimY;
}

uint32_t
GPUDriver::getBlockDimZ() const
{
    return cachedBlockDimZ;
}

uint32_t
GPUDriver::getGridDimX() const
{
    return cachedGridDimX;
}

uint32_t
GPUDriver::getGridDimY() const
{
    return cachedGridDimY;
}

uint32_t
GPUDriver::getGridDimZ() const
{
    return cachedGridDimZ;
}

bool
GPUDriver::voteAll(bool predicate)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            return ctx->voteAll(0xFFFFFFFF, predicate);
        }
    }
    return predicate;
}

bool
GPUDriver::voteAny(bool predicate)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            return ctx->voteAny(0xFFFFFFFF, predicate);
        }
    }
    return predicate;
}

bool
GPUDriver::voteUni(bool predicate)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            return ctx->voteUni(0xFFFFFFFF, predicate);
        }
    }
    return true;
}

uint64_t
GPUDriver::ballot(bool predicate)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            return ctx->ballot(0xFFFFFFFF, predicate);
        }
    }
    return predicate ? 0xFFFFFFFF : 0;
}

uint64_t
GPUDriver::shuffle(uint64_t value, uint32_t srcLane)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            return ctx->shuffle(value, srcLane);
        }
    }
    return value;
}

uint64_t
GPUDriver::shuffleUp(uint64_t value, uint32_t delta)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            return ctx->shuffleUp(value, delta);
        }
    }
    return value;
}

uint64_t
GPUDriver::shuffleDown(uint64_t value, uint32_t delta)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            return ctx->shuffleDown(value, delta);
        }
    }
    return value;
}

uint64_t
GPUDriver::shuffleXor(uint64_t value, uint32_t laneMask)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            return ctx->shuffleXor(value, laneMask);
        }
    }
    return value;
}

void
GPUDriver::barrier(uint32_t barrierId)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            ctx->barrier(barrierId);
        }
    }
}

uint8_t
GPUDriver::readSharedByte(Addr offset)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            return ctx->readSharedByte(offset);
        }
    }
    return 0;
}

void
GPUDriver::writeSharedByte(Addr offset, uint8_t value)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            ctx->writeSharedByte(offset, value);
        }
    }
}

uint32_t
GPUDriver::readSharedWord(Addr offset)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            return ctx->readSharedWord(offset);
        }
    }
    return 0;
}

void
GPUDriver::writeSharedWord(Addr offset, uint32_t value)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            ctx->writeSharedWord(offset, value);
        }
    }
}

void
GPUDriver::diverge(uint64_t takenMask, Addr reconvPC)
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            ctx->diverge(takenMask, reconvPC);
        }
    }
}

void
GPUDriver::join()
{
    if (gpu) {
        auto* ctx = gpu->getExecContext();
        if (ctx) {
            ctx->join();
        }
    }
}

void
GPUDriver::setCurrentThread(uint32_t threadId)
{
    currentThreadId = threadId;
    updateCachedValues();
}

void
GPUDriver::advanceThread()
{
    currentThreadId++;
    if (currentThreadId < totalThreads) {
        updateCachedValues();
    }
}

} // namespace simt
} // namespace gem5
