/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT Execution Unit implementation
 */

#include "arch/riscv/simt/simt_unit.hh"

#include <algorithm>

#include "base/logging.hh"
#include "debug/SIMT.hh"

namespace gem5
{

namespace RiscvISA
{

SimtUnit::SimtUnit(SimtContext* ctx, const Config& cfg)
    : config(cfg), simtContext(ctx), scheduler(nullptr)
{
    if (ctx) {
        scheduler = ctx->getScheduler();
    }

    activeWarps.resize(config.maxActiveWarps);
    for (auto& ws : activeWarps) {
        ws = WarpExecState(config.warpSize);
    }

    executionLanes.resize(config.numLanes);
    for (uint32_t i = 0; i < config.numLanes; i++) {
        executionLanes[i].laneId = i;
    }

    DPRINTF(SIMT, "SimtUnit created: %u lanes, %u warps, %u mem ports\n",
            config.numLanes, config.maxActiveWarps, config.numMemPorts);
}

void
SimtUnit::tick()
{
    if (!simtContext || !simtContext->isSimtMode()) {
        return;
    }

    stats.cyclesExecuting++;

    // Pipeline stages in reverse order to avoid data hazards
    stageWriteback();
    stageMemory();
    stageExecute();
    stageDecode();
    stageFetch();
}

void
SimtUnit::reset()
{
    for (auto& ws : activeWarps) {
        ws.reset();
    }

    while (!readyQueue.empty()) {
        readyQueue.pop();
    }

    while (!pendingMemRequests.empty()) {
        pendingMemRequests.pop();
    }

    for (auto& lane : executionLanes) {
        lane.reset();
    }

    stats.reset();
}

bool
SimtUnit::isIdle() const
{
    for (const auto& ws : activeWarps) {
        if (ws.executing) return false;
    }
    return readyQueue.empty() && pendingMemRequests.empty();
}

void
SimtUnit::submitWarp(Warp* warp)
{
    if (!warp) return;

    readyQueue.push(warp);
    DPRINTF(SIMT, "Warp %u submitted to execution unit\n", warp->getId());
}

void
SimtUnit::retireWarp(Warp* warp)
{
    if (!warp) return;

    for (auto& ws : activeWarps) {
        if (ws.warp == warp) {
            ws.reset();
            stats.warpsExecuted++;
            DPRINTF(SIMT, "Warp %u retired\n", warp->getId());
            return;
        }
    }
}

uint32_t
SimtUnit::getActiveWarpCount() const
{
    uint32_t count = 0;
    for (const auto& ws : activeWarps) {
        if (ws.executing) count++;
    }
    return count;
}

void
SimtUnit::executeLane(uint32_t laneId, LaneState& state)
{
    if (!state.active) {
        stats.lanesInactive++;
        return;
    }

    stats.lanesActive++;
    state.hasResult = true;

    // Actual execution would be done by the instruction
    // Here we just track the lane executed
    DPRINTF(SIMT, "Lane %u executed at PC 0x%lx\n", laneId, state.pc);
}

void
SimtUnit::executeAllLanes(WarpExecState& warpState)
{
    if (!warpState.warp) return;

    const ThreadMask<>& activeMask = warpState.warp->getActiveMask();
    uint32_t warpSize = config.warpSize;

    for (uint32_t i = 0; i < warpSize; i++) {
        warpState.lanes[i].active = activeMask.test(i);
        warpState.lanes[i].pc = warpState.pc;
        executeLane(i, warpState.lanes[i]);
    }

    stats.instructionsExecuted++;
}

SimtUnit::CoalescedMemRequest
SimtUnit::coalesceMemoryAccesses(const std::vector<LaneState>& lanes)
{
    CoalescedMemRequest req;
    req.isLoad = false;
    req.completed = false;

    std::vector<Addr> addrs;
    std::vector<uint32_t> laneIds;

    for (const auto& lane : lanes) {
        if (lane.active && lane.memAccess) {
            addrs.push_back(lane.memAddr);
            laneIds.push_back(lane.laneId);
            req.isLoad = lane.isLoad;
        }
    }

    if (addrs.empty()) {
        return req;
    }

    // Simple coalescing: find minimum address and span
    Addr minAddr = *std::min_element(addrs.begin(), addrs.end());
    Addr maxAddr = *std::max_element(addrs.begin(), addrs.end());

    req.baseAddr = minAddr & ~(MemoryCoalescer::CACHE_LINE_SIZE - 1);
    req.size = ((maxAddr - req.baseAddr) / MemoryCoalescer::CACHE_LINE_SIZE + 1)
               * MemoryCoalescer::CACHE_LINE_SIZE;
    req.laneIds = laneIds;
    req.laneAddrs = addrs;

    if (req.size <= MemoryCoalescer::CACHE_LINE_SIZE) {
        stats.memoryCoalesced++;
    } else {
        stats.memoryUncoalesced++;
    }

    return req;
}

void
SimtUnit::issueMemoryRequest(const CoalescedMemRequest& req)
{
    pendingMemRequests.push(req);
    DPRINTF(SIMT, "Memory request issued: addr=0x%lx, size=%u, %s\n",
            req.baseAddr, req.size, req.isLoad ? "load" : "store");
}

void
SimtUnit::completeMemoryRequest(const CoalescedMemRequest& req)
{
    DPRINTF(SIMT, "Memory request completed: addr=0x%lx\n", req.baseAddr);
}

void
SimtUnit::handleBranchDivergence(WarpExecState& warpState,
                                 const ThreadMask<>& takenMask,
                                 Addr takenPC, Addr notTakenPC)
{
    if (!warpState.warp) return;

    ThreadMask<> activeMask = warpState.warp->getActiveMask();
    ThreadMask<> notTakenMask = activeMask & (~takenMask);

    bool hasTaken = (activeMask & takenMask).any();
    bool hasNotTaken = notTakenMask.any();

    if (hasTaken && hasNotTaken) {
        // Divergence occurred
        stats.divergentBranches++;
        warpState.warp->handleBranch(takenPC, notTakenPC, takenMask);
        DPRINTF(SIMT, "Warp %u diverged: taken=0x%lx, notTaken=0x%lx\n",
                warpState.warp->getId(), takenPC, notTakenPC);
    } else {
        // No divergence
        stats.convergentBranches++;
        warpState.pc = hasTaken ? takenPC : notTakenPC;
    }
}

void
SimtUnit::handleReconvergence(WarpExecState& warpState)
{
    if (!warpState.warp) return;

    if (warpState.warp->hasDivergence()) {
        Addr reconvPC = warpState.warp->getReconvergencePC();
        if (warpState.pc == reconvPC) {
            warpState.warp->reconverge();
            DPRINTF(SIMT, "Warp %u reconverged at PC 0x%lx\n",
                    warpState.warp->getId(), reconvPC);
        }
    }
}

void
SimtUnit::handleBarrier(WarpExecState& warpState, uint32_t barrierId)
{
    if (!warpState.warp) return;

    bool allArrived = warpState.warp->arriveAtBarrier();
    if (!allArrived) {
        stats.barrierStalls++;
        warpState.executing = false;  // Stall until barrier completes
        DPRINTF(SIMT, "Warp %u waiting at barrier %u\n",
                warpState.warp->getId(), barrierId);
    } else {
        DPRINTF(SIMT, "Warp %u passed barrier %u\n",
                warpState.warp->getId(), barrierId);
    }
}

void
SimtUnit::stageFetch()
{
    // Try to issue a new warp if we have capacity
    if (!canIssueWarp() || readyQueue.empty()) {
        return;
    }

    Warp* warp = selectNextWarp();
    if (!warp) return;

    // Find an empty slot
    for (auto& ws : activeWarps) {
        if (!ws.executing) {
            ws.warp = warp;
            ws.pc = warp->getPC();
            ws.executing = true;
            ws.memoryPhase = false;
            ws.writebackPhase = false;
            ws.completedLanes = 0;

            DPRINTF(SIMT, "Warp %u fetched, PC=0x%lx\n",
                    warp->getId(), ws.pc);
            break;
        }
    }
}

void
SimtUnit::stageDecode()
{
    // Decode stage - prepare operands
    // In a real implementation, this would decode the instruction
    // and set up the operand collector
}

void
SimtUnit::stageExecute()
{
    for (auto& ws : activeWarps) {
        if (ws.executing && !ws.memoryPhase && !ws.writebackPhase) {
            executeAllLanes(ws);

            // Check if any lane needs memory access
            bool needsMemory = false;
            for (const auto& lane : ws.lanes) {
                if (lane.active && lane.memAccess) {
                    needsMemory = true;
                    break;
                }
            }

            if (needsMemory) {
                ws.memoryPhase = true;
                CoalescedMemRequest req = coalesceMemoryAccesses(ws.lanes);
                issueMemoryRequest(req);
            } else {
                ws.writebackPhase = true;
            }
        }
    }
}

void
SimtUnit::stageMemory()
{
    // Process pending memory requests
    if (!pendingMemRequests.empty()) {
        CoalescedMemRequest& req = pendingMemRequests.front();

        // Simulate memory latency
        req.completed = true;
        completeMemoryRequest(req);
        pendingMemRequests.pop();

        // Move warps to writeback
        for (auto& ws : activeWarps) {
            if (ws.memoryPhase) {
                ws.memoryPhase = false;
                ws.writebackPhase = true;
            }
        }
    }
}

void
SimtUnit::stageWriteback()
{
    for (auto& ws : activeWarps) {
        if (ws.writebackPhase) {
            collectResults(ws);

            // Advance PC and check for completion
            ws.pc += 4;  // Assuming 4-byte instructions
            if (ws.warp) {
                ws.warp->setPC(ws.pc);
            }

            ws.writebackPhase = false;

            // Check for reconvergence
            handleReconvergence(ws);
        }
    }
}

bool
SimtUnit::canIssueWarp() const
{
    for (const auto& ws : activeWarps) {
        if (!ws.executing) return true;
    }
    return false;
}

Warp*
SimtUnit::selectNextWarp()
{
    if (readyQueue.empty()) return nullptr;

    Warp* warp = readyQueue.front();
    readyQueue.pop();
    return warp;
}

void
SimtUnit::updateWarpState(WarpExecState& state)
{
    if (!state.warp) return;

    // Update active mask based on current divergence state
    // This would be updated after branch resolution
}

void
SimtUnit::collectResults(WarpExecState& state)
{
    if (!state.warp) return;

    for (const auto& lane : state.lanes) {
        if (lane.active && lane.hasResult) {
            // Write result back to warp's register file
            // In a real implementation, this would write to the
            // destination register for this lane
            state.completedLanes++;
        }
    }
}

void
SimtUnit::dumpStats() const
{
    inform("SIMT Unit Statistics:");
    inform("  Cycles executing: %lu", stats.cyclesExecuting);
    inform("  Warps executed: %lu", stats.warpsExecuted);
    inform("  Instructions executed: %lu", stats.instructionsExecuted);
    inform("  Active lanes: %lu", stats.lanesActive);
    inform("  Inactive lanes: %lu", stats.lanesInactive);
    inform("  Lane utilization: %.2f%%",
           100.0 * stats.lanesActive /
           (stats.lanesActive + stats.lanesInactive + 1));
    inform("  Memory coalesced: %lu", stats.memoryCoalesced);
    inform("  Memory uncoalesced: %lu", stats.memoryUncoalesced);
    inform("  Divergent branches: %lu", stats.divergentBranches);
    inform("  Convergent branches: %lu", stats.convergentBranches);
    inform("  Barrier stalls: %lu", stats.barrierStalls);
}

void
SimtUnit::dumpState() const
{
    inform("SIMT Unit State:");
    inform("  Active warps: %u / %u",
           getActiveWarpCount(), config.maxActiveWarps);
    inform("  Ready queue size: %zu", readyQueue.size());
    inform("  Pending memory requests: %zu", pendingMemRequests.size());

    for (uint32_t i = 0; i < activeWarps.size(); i++) {
        const auto& ws = activeWarps[i];
        if (ws.executing) {
            inform("  Slot %u: Warp %u, PC=0x%lx, mem=%d, wb=%d",
                   i, ws.warp ? ws.warp->getId() : 0,
                   ws.pc, ws.memoryPhase, ws.writebackPhase);
        }
    }
}

// MemoryCoalescer implementation

MemoryCoalescer::CoalesceResult
MemoryCoalescer::coalesce(const std::vector<Addr>& addrs,
                          const std::vector<uint32_t>& sizes,
                          const ThreadMask<>& activeMask)
{
    CoalesceResult result;

    if (addrs.empty()) return result;

    // Group addresses by cache line
    std::map<Addr, std::vector<uint32_t>> lineGroups;

    for (size_t i = 0; i < addrs.size(); i++) {
        if (!activeMask.test(i)) continue;

        Addr lineAddr = addrs[i] & ~(CACHE_LINE_SIZE - 1);
        lineGroups[lineAddr].push_back(i);
    }

    // Create coalesced requests
    for (const auto& [lineAddr, lanes] : lineGroups) {
        result.baseAddrs.push_back(lineAddr);
        result.sizes.push_back(CACHE_LINE_SIZE);
        result.laneGroups.push_back(lanes);
    }

    return result;
}

bool
MemoryCoalescer::canCoalesce(Addr addr1, Addr addr2, uint32_t size)
{
    Addr line1 = addr1 & ~(CACHE_LINE_SIZE - 1);
    Addr line2 = addr2 & ~(CACHE_LINE_SIZE - 1);
    return line1 == line2;
}

uint32_t
MemoryCoalescer::getCoalesceEfficiency(const CoalesceResult& result,
                                       uint32_t numActiveThreads)
{
    if (numActiveThreads == 0) return 100;

    uint32_t numTransactions = result.baseAddrs.size();
    uint32_t idealTransactions = 1;  // Best case: all in one line

    return (idealTransactions * 100) / numTransactions;
}

// OperandCollector implementation

bool
OperandCollector::allocate(uint32_t warpId, uint32_t numOperands,
                           uint32_t numLanes, uint32_t& entryId)
{
    for (uint32_t i = 0; i < NUM_ENTRIES; i++) {
        if (!entries[i].ready && entries[i].numOperands == 0) {
            entries[i] = CollectorEntry(numOperands, numLanes);
            entries[i].warpId = warpId;
            entryId = i;
            numUsed++;
            return true;
        }
    }
    return false;
}

void
OperandCollector::collectOperand(uint32_t entryId, uint32_t opIdx,
                                 uint32_t laneId, uint64_t value)
{
    if (entryId >= NUM_ENTRIES) return;

    auto& entry = entries[entryId];
    if (opIdx < entry.numOperands && laneId < entry.operandData[opIdx].size()) {
        entry.operandData[opIdx][laneId] = value;
        entry.collectedOperands++;

        if (entry.collectedOperands >= entry.numOperands) {
            entry.ready = true;
        }
    }
}

bool
OperandCollector::isReady(uint32_t entryId) const
{
    if (entryId >= NUM_ENTRIES) return false;
    return entries[entryId].ready;
}

const OperandCollector::CollectorEntry&
OperandCollector::getEntry(uint32_t entryId) const
{
    static CollectorEntry emptyEntry;
    if (entryId >= NUM_ENTRIES) return emptyEntry;
    return entries[entryId];
}

void
OperandCollector::release(uint32_t entryId)
{
    if (entryId >= NUM_ENTRIES) return;

    entries[entryId] = CollectorEntry();
    numUsed--;
}

void
OperandCollector::reset()
{
    for (auto& entry : entries) {
        entry = CollectorEntry();
    }
    numUsed = 0;
}

} // namespace RiscvISA
} // namespace gem5
