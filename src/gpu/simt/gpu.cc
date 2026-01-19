/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT GPU implementation
 */

#include "gpu/simt/gpu.hh"
#include "gpu/simt/streaming_multiprocessor.hh"
#include "gpu/simt/gpu_exec_context.hh"
#include "base/trace.hh"
#include "debug/SimtGpuCore.hh"

namespace gem5 {
namespace simt {

GPU::GPU(const Params& p)
    : ClockedObject(p),
      gpuId(p.gpu_id),
      gpuName(p.gpu_name),
      numSMs(p.num_sms),
      warpSize(p.warp_size),
      maxThreadsPerBlock(p.max_threads_per_block),
      maxBlocksPerGrid(p.max_blocks_per_grid),
      system(p.system),
      dcachePort("dcache_port", this),
      icachePort("icache_port", this),
      nextKernelId(1),
      tickEvent([this]{ tick(); }, name()),
      stats(this)
{
    DPRINTF(SimtGpuCore, "Creating GPU %s with %d SMs, warp size %d\n",
            gpuName, numSMs, warpSize);

    // Create SMs from parameters
    for (auto sm : p.sm) {
        sms.push_back(sm);
        sm->setGPU(this);
    }

    // Create GPU execution context
    execContext = std::make_unique<GPUExecContext>(this);
}

GPU::~GPU()
{
    // Clean up pending blocks
    while (!pendingBlocks.empty()) {
        delete pendingBlocks.front();
        pendingBlocks.pop();
    }

    for (auto block : activeBlocks) {
        delete block;
    }
}

void
GPU::init()
{
    ClockedObject::init();

    DPRINTF(SimtGpuCore, "GPU %s initialized with %lu SMs\n",
            gpuName, sms.size());
}

void
GPU::startup()
{
    ClockedObject::startup();

    // Schedule first tick
    schedule(tickEvent, clockEdge());

    DPRINTF(SimtGpuCore, "GPU %s started\n", gpuName);
}

Port&
GPU::getPort(const std::string& if_name, PortID idx)
{
    if (if_name == "dcache_port") {
        return dcachePort;
    } else if (if_name == "icache_port") {
        return icachePort;
    }
    return ClockedObject::getPort(if_name, idx);
}

uint64_t
GPU::launchKernel(const KernelDescriptor& kernel)
{
    KernelDescriptor k = kernel;
    k.kernelId = nextKernelId++;

    DPRINTF(SimtGpuCore, "Launching kernel %lu: grid(%d,%d,%d) block(%d,%d,%d)\n",
            k.kernelId, k.gridDimX, k.gridDimY, k.gridDimZ,
            k.blockDimX, k.blockDimY, k.blockDimZ);

    // Create thread blocks
    uint32_t blockIdx = 0;
    for (uint32_t z = 0; z < k.gridDimZ; z++) {
        for (uint32_t y = 0; y < k.gridDimY; y++) {
            for (uint32_t x = 0; x < k.gridDimX; x++) {
                ThreadBlock* block = new ThreadBlock();
                block->blockIdX = x;
                block->blockIdY = y;
                block->blockIdZ = z;
                block->blockIdx = blockIdx++;
                block->kernel = &activeKernels.back();
                block->assignedSM = nullptr;
                block->completed = false;

                pendingBlocks.push(block);
            }
        }
    }

    activeKernels.push_back(k);
    stats.kernelsLaunched++;

    // Try to schedule blocks immediately
    scheduleBlocks();

    return k.kernelId;
}

bool
GPU::isKernelComplete(uint64_t kernelId) const
{
    for (const auto& k : activeKernels) {
        if (k.kernelId == kernelId) {
            return false;
        }
    }
    return true;
}

void
GPU::waitKernelComplete(uint64_t kernelId)
{
    // In simulation, this would involve event scheduling
    // For now, just check completion status
    while (!isKernelComplete(kernelId)) {
        // Process events
    }
}

void
GPU::scheduleBlock(ThreadBlock* block)
{
    pendingBlocks.push(block);
    scheduleBlocks();
}

void
GPU::blockCompleted(ThreadBlock* block)
{
    DPRINTF(SimtGpuCore, "Block %d completed\n", block->blockIdx);

    // Remove from active blocks
    auto it = std::find(activeBlocks.begin(), activeBlocks.end(), block);
    if (it != activeBlocks.end()) {
        activeBlocks.erase(it);
    }

    stats.blocksCompleted++;

    // Check if kernel is complete
    const KernelDescriptor* kernel = block->kernel;
    bool kernelComplete = true;
    for (auto b : activeBlocks) {
        if (b->kernel == kernel) {
            kernelComplete = false;
            break;
        }
    }

    // Also check pending blocks
    std::queue<ThreadBlock*> tempQueue;
    while (!pendingBlocks.empty()) {
        ThreadBlock* b = pendingBlocks.front();
        pendingBlocks.pop();
        if (b->kernel == kernel) {
            kernelComplete = false;
        }
        tempQueue.push(b);
    }
    pendingBlocks = tempQueue;

    if (kernelComplete) {
        DPRINTF(SimtGpuCore, "Kernel %lu completed\n", kernel->kernelId);
        stats.kernelsCompleted++;

        // Remove from active kernels
        activeKernels.erase(
            std::remove_if(activeKernels.begin(), activeKernels.end(),
                [kernel](const KernelDescriptor& k) {
                    return k.kernelId == kernel->kernelId;
                }),
            activeKernels.end());
    }

    delete block;

    // Try to schedule more blocks
    scheduleBlocks();
}

void
GPU::scheduleBlocks()
{
    while (!pendingBlocks.empty()) {
        StreamingMultiprocessor* sm = findAvailableSM();
        if (!sm) {
            break;  // No available SM
        }

        ThreadBlock* block = pendingBlocks.front();
        pendingBlocks.pop();

        DPRINTF(SimtGpuCore, "Scheduling block %d to SM %d\n",
                block->blockIdx, sm->getId());

        block->assignedSM = sm;
        activeBlocks.push_back(block);
        sm->assignBlock(block);

        stats.blocksScheduled++;
    }
}

StreamingMultiprocessor*
GPU::findAvailableSM()
{
    // Simple round-robin with availability check
    static uint32_t lastSM = 0;

    for (uint32_t i = 0; i < numSMs; i++) {
        uint32_t smIdx = (lastSM + i) % numSMs;
        if (sms[smIdx]->canAcceptBlock()) {
            lastSM = smIdx + 1;
            return sms[smIdx];
        }
    }

    return nullptr;
}

bool
GPU::sendMemRequest(PacketPtr pkt, int smId)
{
    // Forward to dcache port
    if (dcachePort.sendTimingReq(pkt)) {
        return true;
    }
    return false;
}

void
GPU::handleMemResponse(PacketPtr pkt)
{
    // Route response back to requesting SM
    // Implementation depends on how we track pending requests
}

void
GPU::tick()
{
    stats.totalCycles++;

    bool anyActive = false;

    // Tick all SMs
    for (auto sm : sms) {
        if (sm->getActiveWarpCount() > 0) {
            sm->tick();
            anyActive = true;
        }
    }

    if (anyActive) {
        stats.busyCycles++;
    } else {
        stats.idleCycles++;
    }

    // Schedule next tick
    schedule(tickEvent, clockEdge(Cycles(1)));
}

void
GPU::regStats()
{
    ClockedObject::regStats();
}

// GPUStats implementation
GPU::GPUStats::GPUStats(GPU* gpu)
    : statistics::Group(gpu),
      ADD_STAT(kernelsLaunched, statistics::units::Count::get(),
               "Number of kernels launched"),
      ADD_STAT(kernelsCompleted, statistics::units::Count::get(),
               "Number of kernels completed"),
      ADD_STAT(blocksScheduled, statistics::units::Count::get(),
               "Number of thread blocks scheduled"),
      ADD_STAT(blocksCompleted, statistics::units::Count::get(),
               "Number of thread blocks completed"),
      ADD_STAT(totalCycles, statistics::units::Cycle::get(),
               "Total GPU cycles"),
      ADD_STAT(busyCycles, statistics::units::Cycle::get(),
               "Busy GPU cycles"),
      ADD_STAT(idleCycles, statistics::units::Cycle::get(),
               "Idle GPU cycles"),
      ADD_STAT(smUtilization, statistics::units::Ratio::get(),
               "SM utilization"),
      ADD_STAT(blockExecutionTime, statistics::units::Cycle::get(),
               "Block execution time histogram"),
      ADD_STAT(kernelExecutionTime, statistics::units::Cycle::get(),
               "Kernel execution time histogram")
{
    smUtilization
        .init(gpu->numSMs)
        .flags(statistics::total);

    blockExecutionTime
        .init(20)
        .flags(statistics::pdf);

    kernelExecutionTime
        .init(20)
        .flags(statistics::pdf);
}

// GPUPort implementation
bool
GPUPort::recvTimingResp(PacketPtr pkt)
{
    gpu->handleMemResponse(pkt);
    return true;
}

void
GPUPort::recvReqRetry()
{
    // Handle retry
}

} // namespace simt
} // namespace gem5
