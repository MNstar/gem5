/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * Streaming Multiprocessor implementation
 */

#include "gpu/simt/streaming_multiprocessor.hh"
#include "gpu/simt/gpu.hh"
#include "base/trace.hh"
#include "debug/SimtGpuCore.hh"

namespace gem5 {
namespace simt {

// WarpScheduler implementation
WarpScheduler::WarpScheduler(Policy policy, uint32_t maxWarps)
    : policy(policy), maxWarps(maxWarps), lastScheduled(0)
{
}

void
WarpScheduler::addWarp(Warp* warp)
{
    readyWarps.push_back(warp);
}

void
WarpScheduler::removeWarp(Warp* warp)
{
    auto it = std::find(readyWarps.begin(), readyWarps.end(), warp);
    if (it != readyWarps.end()) {
        readyWarps.erase(it);
        return;
    }

    it = std::find(stalledWarps.begin(), stalledWarps.end(), warp);
    if (it != stalledWarps.end()) {
        stalledWarps.erase(it);
    }
}

Warp*
WarpScheduler::selectWarp()
{
    if (readyWarps.empty()) {
        return nullptr;
    }

    Warp* selected = nullptr;

    switch (policy) {
      case ROUND_ROBIN:
      case LRR:
        lastScheduled = (lastScheduled + 1) % readyWarps.size();
        selected = readyWarps[lastScheduled];
        break;

      case GREEDY_THEN_OLDEST:
      case GTO:
        // Prefer the same warp if still ready, otherwise oldest
        if (lastScheduled < readyWarps.size()) {
            selected = readyWarps[lastScheduled];
        } else {
            selected = readyWarps.front();
            lastScheduled = 0;
        }
        break;

      case TWO_LEVEL:
        // Simplified two-level: just round-robin for now
        lastScheduled = (lastScheduled + 1) % readyWarps.size();
        selected = readyWarps[lastScheduled];
        break;

      default:
        selected = readyWarps.front();
        break;
    }

    return selected;
}

void
WarpScheduler::warpStalled(Warp* warp)
{
    auto it = std::find(readyWarps.begin(), readyWarps.end(), warp);
    if (it != readyWarps.end()) {
        readyWarps.erase(it);
        stalledWarps.push_back(warp);
    }
}

void
WarpScheduler::warpReady(Warp* warp)
{
    auto it = std::find(stalledWarps.begin(), stalledWarps.end(), warp);
    if (it != stalledWarps.end()) {
        stalledWarps.erase(it);
        readyWarps.push_back(warp);
    }
}

// StreamingMultiprocessor implementation
StreamingMultiprocessor::StreamingMultiprocessor(const Params& p)
    : SimObject(p),
      gpu(nullptr),
      smId(p.sm_id),
      warpSize(p.warp_size),
      maxWarpsPerSM(p.max_warps_per_sm),
      maxThreadsPerSM(p.max_threads_per_sm),
      maxBlocksPerSM(p.max_blocks_per_sm),
      numLanes(p.num_lanes),
      fetchWidth(p.fetch_width),
      issueWidth(p.issue_width),
      intLatency(p.int_latency),
      fpLatency(p.fp_latency),
      sfuLatency(p.sfu_latency),
      sharedMemSize(p.shared_mem_size),
      sharedMemBanks(p.shared_mem_banks),
      usedIntRegs(0),
      usedFpRegs(0),
      stats(this)
{
    // Create warp scheduler
    WarpScheduler::Policy policy = WarpScheduler::GTO;
    const std::string& policyStr = p.warp_scheduler_policy;
    if (policyStr == "RoundRobin") policy = WarpScheduler::ROUND_ROBIN;
    else if (policyStr == "GreedyThenOldest") policy = WarpScheduler::GTO;
    else if (policyStr == "LRR") policy = WarpScheduler::LRR;
    else if (policyStr == "GTO") policy = WarpScheduler::GTO;
    else if (policyStr == "TwoLevel") policy = WarpScheduler::TWO_LEVEL;
    scheduler = std::make_unique<WarpScheduler>(policy, maxWarpsPerSM);

    DPRINTF(SimtGpuCore, "SM %d created: warpSize=%d, maxWarps=%d, lanes=%d\n",
            smId, warpSize, maxWarpsPerSM, numLanes);
}

StreamingMultiprocessor::~StreamingMultiprocessor()
{
    for (auto warp : activeWarps) {
        delete warp;
    }
}

bool
StreamingMultiprocessor::canAcceptBlock() const
{
    // Check if we can accept another block
    if (activeBlocks.size() >= maxBlocksPerSM) {
        return false;
    }

    // Check warp capacity
    // Each block needs ceil(threadsPerBlock / warpSize) warps
    // For simplicity, assume we have room
    return activeWarps.size() < maxWarpsPerSM;
}

void
StreamingMultiprocessor::assignBlock(ThreadBlock* block)
{
    DPRINTF(SimtGpuCore, "SM %d: Assigned block %d\n", smId, block->blockIdx);

    activeBlocks.push_back(block);

    // Allocate shared memory for this block
    sharedMemory.push_back(std::vector<uint8_t>(sharedMemSize, 0));

    // Create warps for this block
    createWarpsForBlock(block);
}

void
StreamingMultiprocessor::createWarpsForBlock(ThreadBlock* block)
{
    uint32_t threadsPerBlock = block->kernel->threadsPerBlock();
    uint32_t numWarps = (threadsPerBlock + warpSize - 1) / warpSize;

    DPRINTF(SimtGpuCore, "SM %d: Creating %d warps for block %d (%d threads)\n",
            smId, numWarps, block->blockIdx, threadsPerBlock);

    for (uint32_t i = 0; i < numWarps; i++) {
        Warp* warp = new Warp(activeWarps.size(), warpSize);
        warp->warpIdInBlock = i;
        warp->block = block;
        warp->pc = block->kernel->kernelPC;

        // Set active mask (all threads in warp, except last warp may be partial)
        uint32_t threadsInWarp = std::min(warpSize,
            threadsPerBlock - i * warpSize);
        warp->activeMask = (1ULL << threadsInWarp) - 1;

        activeWarps.push_back(warp);
        scheduler->addWarp(warp);
    }
}

void
StreamingMultiprocessor::blockCompleted(ThreadBlock* block)
{
    DPRINTF(SimtGpuCore, "SM %d: Block %d completed\n", smId, block->blockIdx);

    // Remove block from active list
    auto it = std::find(activeBlocks.begin(), activeBlocks.end(), block);
    if (it != activeBlocks.end()) {
        size_t idx = it - activeBlocks.begin();
        activeBlocks.erase(it);

        // Free shared memory
        if (idx < sharedMemory.size()) {
            sharedMemory.erase(sharedMemory.begin() + idx);
        }
    }

    // Notify GPU
    gpu->blockCompleted(block);
}

void
StreamingMultiprocessor::warpCompleted(Warp* warp)
{
    DPRINTF(SimtGpuCore, "SM %d: Warp %d completed\n", smId, warp->warpId);

    scheduler->removeWarp(warp);

    // Check if all warps in block are complete
    ThreadBlock* block = warp->block;
    bool blockComplete = true;
    for (auto w : activeWarps) {
        if (w->block == block && w->state != Warp::COMPLETED) {
            blockComplete = false;
            break;
        }
    }

    // Remove warp
    auto it = std::find(activeWarps.begin(), activeWarps.end(), warp);
    if (it != activeWarps.end()) {
        activeWarps.erase(it);
    }
    delete warp;

    if (blockComplete) {
        blockCompleted(block);
    }
}

void
StreamingMultiprocessor::tick()
{
    // Select and execute warps
    for (uint32_t i = 0; i < issueWidth; i++) {
        Warp* warp = scheduler->selectWarp();
        if (!warp) {
            break;
        }

        executeWarp(warp);
    }

    // Update pipeline stages
    for (auto& stage : executionPipeline) {
        if (stage.warp && stage.remainingCycles > 0) {
            stage.remainingCycles--;
            if (stage.remainingCycles == 0) {
                // Instruction complete
                scheduler->warpReady(stage.warp);
                stage.warp = nullptr;
            }
        }
    }

    stats.cyclesActive++;
}

void
StreamingMultiprocessor::executeWarp(Warp* warp)
{
    if (warp->state != Warp::READY) {
        return;
    }

    stats.warpsExecuted++;
    stats.instructionsExecuted += __builtin_popcountll(warp->activeMask);

    // Simplified execution - just advance PC
    // In real implementation, would decode and execute instruction
    warp->pc += 4;

    // Check for completion (simplified)
    // In real implementation, would check for exit instruction
}

uint8_t
StreamingMultiprocessor::readSharedMem(uint32_t blockIdx, Addr offset)
{
    if (blockIdx < sharedMemory.size() && offset < sharedMemSize) {
        stats.sharedMemAccesses++;
        return sharedMemory[blockIdx][offset];
    }
    return 0;
}

void
StreamingMultiprocessor::writeSharedMem(uint32_t blockIdx, Addr offset,
                                        uint8_t val)
{
    if (blockIdx < sharedMemory.size() && offset < sharedMemSize) {
        stats.sharedMemAccesses++;
        sharedMemory[blockIdx][offset] = val;
    }
}

void
StreamingMultiprocessor::coalesceMemoryRequests(Warp* warp,
                                                 const std::vector<Addr>& addrs,
                                                 bool isWrite)
{
    stats.memoryRequests += addrs.size();

    // Simple coalescing: group by cache line
    const Addr cacheLineSize = 128;
    std::set<Addr> cacheLines;

    for (Addr addr : addrs) {
        cacheLines.insert(addr & ~(cacheLineSize - 1));
    }

    stats.coalescedRequests += cacheLines.size();
}

void
StreamingMultiprocessor::regStats()
{
    SimObject::regStats();
}

// SMStats implementation
StreamingMultiprocessor::SMStats::SMStats(StreamingMultiprocessor* sm)
    : statistics::Group(sm),
      ADD_STAT(cyclesActive, statistics::units::Cycle::get(),
               "Active cycles"),
      ADD_STAT(cyclesIdle, statistics::units::Cycle::get(),
               "Idle cycles"),
      ADD_STAT(warpsExecuted, statistics::units::Count::get(),
               "Warps executed"),
      ADD_STAT(instructionsExecuted, statistics::units::Count::get(),
               "Instructions executed"),
      ADD_STAT(divergentBranches, statistics::units::Count::get(),
               "Divergent branches"),
      ADD_STAT(memoryRequests, statistics::units::Count::get(),
               "Memory requests"),
      ADD_STAT(coalescedRequests, statistics::units::Count::get(),
               "Coalesced memory requests"),
      ADD_STAT(sharedMemAccesses, statistics::units::Count::get(),
               "Shared memory accesses"),
      ADD_STAT(barrierStalls, statistics::units::Count::get(),
               "Barrier stall cycles")
{
}

} // namespace simt
} // namespace gem5
