/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT instruction implementations for RISC-V
 */

#include "arch/riscv/insts/simt.hh"

#include "arch/riscv/isa.hh"
#include "arch/riscv/regs/int.hh"
#include "arch/riscv/utility.hh"
#include "base/logging.hh"
#include "cpu/base.hh"
#include "cpu/thread_context.hh"
#include "debug/SIMT.hh"

namespace gem5
{

namespace RiscvISA
{

std::string
SimtInst::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic;
    return ss.str();
}

// SimtEnter implementation
SimtEnter::SimtEnter(ExtMachInst machInst)
    : SimtInst("simt.enter", machInst, No_OpClass)
{
    // Extract register indices from instruction
    destRegIdx = intRegClass[machInst.rd];
    srcRegIdx1 = intRegClass[machInst.rs1];
    srcRegIdx2 = intRegClass[machInst.rs2];

    setDestRegIdx(_numDestRegs++, destRegIdx);
    setSrcRegIdx(_numSrcRegs++, srcRegIdx1);
    setSrcRegIdx(_numSrcRegs++, srcRegIdx2);
}

Fault
SimtEnter::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    // Read kernel PC and number of threads
    uint64_t kernelPC = xc->getRegOperand(this, 0);
    uint64_t numThreads = xc->getRegOperand(this, 1);

    DPRINTF(SIMT, "simt.enter: kernelPC=0x%lx, numThreads=%lu\n",
            kernelPC, numThreads);

    // Save return address (current PC + 4)
    auto pc = xc->pcState().as<PCState>();
    xc->setRegOperand(this, 0, pc.pc() + 4);

    // Enter SIMT mode through ISA's SimtContext
    ThreadContext *tc = xc->tcBase();
    ISA *isa = dynamic_cast<ISA*>(tc->getIsaPtr());
    if (isa && isa->getEnableSimt()) {
        isa->enterSimtMode(kernelPC, numThreads);
        DPRINTF(SIMT, "Entered SIMT mode with %lu threads\n", numThreads);
    } else {
        warn_once("simt.enter: SIMT extension not enabled\n");
    }

    return NoFault;
}

std::string
SimtEnter::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic << " " << registerName(destRegIdx)
       << ", " << registerName(srcRegIdx1)
       << ", " << registerName(srcRegIdx2);
    return ss.str();
}

// SimtExit implementation
SimtExit::SimtExit(ExtMachInst machInst)
    : SimtInst("simt.exit", machInst, No_OpClass)
{
}

Fault
SimtExit::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    DPRINTF(SIMT, "simt.exit: Exiting SIMT mode\n");

    // Exit SIMT mode through ISA's SimtContext
    ThreadContext *tc = xc->tcBase();
    ISA *isa = dynamic_cast<ISA*>(tc->getIsaPtr());
    if (isa && isa->getEnableSimt()) {
        isa->exitSimtMode();
        DPRINTF(SIMT, "Exited SIMT mode\n");
    }

    return NoFault;
}

std::string
SimtExit::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    return mnemonic;
}

// SimtBarrier implementation
SimtBarrier::SimtBarrier(ExtMachInst machInst)
    : SimtInst("simt.barrier", machInst, No_OpClass),
      barrierId(machInst.imm12)
{
}

Fault
SimtBarrier::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    DPRINTF(SIMT, "simt.barrier: barrier_id=%u\n", barrierId);

    // TODO: Implement barrier synchronization
    warn_once("simt.barrier: Barrier synchronization not fully implemented yet");

    return NoFault;
}

std::string
SimtBarrier::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic << " " << barrierId;
    return ss.str();
}

// SimtDiverge implementation
SimtDiverge::SimtDiverge(ExtMachInst machInst)
    : SimtInst("simt.diverge", machInst, No_OpClass)
{
    srcRegIdx1 = intRegClass[machInst.rs1];
    srcRegIdx2 = intRegClass[machInst.rs2];

    setSrcRegIdx(_numSrcRegs++, srcRegIdx1);
    setSrcRegIdx(_numSrcRegs++, srcRegIdx2);
}

Fault
SimtDiverge::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    uint64_t condMask = xc->getRegOperand(this, 0);
    uint64_t reconvPC = xc->getRegOperand(this, 1);

    DPRINTF(SIMT, "simt.diverge: condMask=0x%lx, reconvPC=0x%lx\n",
            condMask, reconvPC);

    // TODO: Push to divergence stack
    warn_once("simt.diverge: Divergence handling not fully implemented yet");

    return NoFault;
}

std::string
SimtDiverge::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic << " " << registerName(srcRegIdx1)
       << ", " << registerName(srcRegIdx2);
    return ss.str();
}

// SimtJoin implementation
SimtJoin::SimtJoin(ExtMachInst machInst)
    : SimtInst("simt.join", machInst, No_OpClass)
{
}

Fault
SimtJoin::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    DPRINTF(SIMT, "simt.join: Reconverging threads\n");

    // TODO: Pop from divergence stack
    warn_once("simt.join: Thread reconvergence not fully implemented yet");

    return NoFault;
}

std::string
SimtJoin::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    return mnemonic;
}

// SimtLaneId implementation
SimtLaneId::SimtLaneId(ExtMachInst machInst)
    : SimtInst("simt.laneid", machInst, No_OpClass)
{
    destRegIdx = intRegClass[machInst.rd];
    setDestRegIdx(_numDestRegs++, destRegIdx);
}

Fault
SimtLaneId::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    uint64_t laneId = 0;

    // Read lane ID from SimtContext
    ThreadContext *tc = xc->tcBase();
    ISA *isa = dynamic_cast<ISA*>(tc->getIsaPtr());
    if (isa && isa->getEnableSimt()) {
        SimtContext *ctx = isa->getSimtContext();
        if (ctx && ctx->isSimtMode()) {
            Warp *warp = ctx->getCurrentWarp();
            if (warp) {
                laneId = ctx->getCurrentLaneId();
            }
        }
    }

    xc->setRegOperand(this, 0, laneId);
    DPRINTF(SIMT, "simt.laneid: laneId=%lu\n", laneId);

    return NoFault;
}

std::string
SimtLaneId::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic << " " << registerName(destRegIdx);
    return ss.str();
}

// SimtWarpId implementation
SimtWarpId::SimtWarpId(ExtMachInst machInst)
    : SimtInst("simt.warpid", machInst, No_OpClass)
{
    destRegIdx = intRegClass[machInst.rd];
    setDestRegIdx(_numDestRegs++, destRegIdx);
}

Fault
SimtWarpId::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    uint64_t warpId = 0;

    // Read warp ID from SimtContext
    ThreadContext *tc = xc->tcBase();
    ISA *isa = dynamic_cast<ISA*>(tc->getIsaPtr());
    if (isa && isa->getEnableSimt()) {
        SimtContext *ctx = isa->getSimtContext();
        if (ctx && ctx->isSimtMode()) {
            Warp *warp = ctx->getCurrentWarp();
            if (warp) {
                warpId = warp->getId();
            }
        }
    }

    xc->setRegOperand(this, 0, warpId);
    DPRINTF(SIMT, "simt.warpid: warpId=%lu\n", warpId);

    return NoFault;
}

std::string
SimtWarpId::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic << " " << registerName(destRegIdx);
    return ss.str();
}

// SimtActiveMask implementation
SimtActiveMask::SimtActiveMask(ExtMachInst machInst)
    : SimtInst("simt.activemask", machInst, No_OpClass)
{
    destRegIdx = intRegClass[machInst.rd];
    setDestRegIdx(_numDestRegs++, destRegIdx);
}

Fault
SimtActiveMask::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    uint64_t activeMask = 0xFFFFFFFF;  // All threads active by default

    // Read active mask from SimtContext
    ThreadContext *tc = xc->tcBase();
    ISA *isa = dynamic_cast<ISA*>(tc->getIsaPtr());
    if (isa && isa->getEnableSimt()) {
        SimtContext *ctx = isa->getSimtContext();
        if (ctx && ctx->isSimtMode()) {
            Warp *warp = ctx->getCurrentWarp();
            if (warp) {
                activeMask = warp->getActiveMask().toUint64();
            }
        }
    }

    xc->setRegOperand(this, 0, activeMask);
    DPRINTF(SIMT, "simt.activemask: mask=0x%lx\n", activeMask);

    return NoFault;
}

std::string
SimtActiveMask::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic << " " << registerName(destRegIdx);
    return ss.str();
}

// SimtVote implementation
SimtVote::SimtVote(ExtMachInst machInst, VoteType type)
    : SimtInst("simt.vote", machInst, No_OpClass),
      voteType(type)
{
    srcRegIdx = intRegClass[machInst.rs1];
    destRegIdx = intRegClass[machInst.rd];

    setSrcRegIdx(_numSrcRegs++, srcRegIdx);
    setDestRegIdx(_numDestRegs++, destRegIdx);
}

Fault
SimtVote::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    uint64_t srcVal = xc->getRegOperand(this, 0);
    uint64_t result = 0;

    // TODO: Implement actual voting across warp threads
    switch (voteType) {
        case VOTE_ALL:
            result = (srcVal != 0) ? 1 : 0;
            break;
        case VOTE_ANY:
            result = (srcVal != 0) ? 1 : 0;
            break;
        case VOTE_UNI:
            result = 1;  // All same by default in single-thread simulation
            break;
    }

    xc->setRegOperand(this, 0, result);

    DPRINTF(SIMT, "simt.vote: type=%d, result=%lu\n", voteType, result);

    return NoFault;
}

std::string
SimtVote::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic;
    switch (voteType) {
        case VOTE_ALL: ss << ".all"; break;
        case VOTE_ANY: ss << ".any"; break;
        case VOTE_UNI: ss << ".uni"; break;
    }
    ss << " " << registerName(destRegIdx)
       << ", " << registerName(srcRegIdx);
    return ss.str();
}

// SimtShuffle implementation
SimtShuffle::SimtShuffle(ExtMachInst machInst)
    : SimtInst("simt.shfl", machInst, No_OpClass)
{
    srcRegIdx1 = intRegClass[machInst.rs1];
    srcRegIdx2 = intRegClass[machInst.rs2];
    destRegIdx = intRegClass[machInst.rd];

    setSrcRegIdx(_numSrcRegs++, srcRegIdx1);
    setSrcRegIdx(_numSrcRegs++, srcRegIdx2);
    setDestRegIdx(_numDestRegs++, destRegIdx);
}

Fault
SimtShuffle::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    uint64_t srcVal = xc->getRegOperand(this, 0);
    uint64_t srcLane = xc->getRegOperand(this, 1);

    // TODO: Implement actual shuffle across warp threads
    // For now, just return the source value (identity shuffle)
    uint64_t result = srcVal;

    xc->setRegOperand(this, 0, result);

    DPRINTF(SIMT, "simt.shfl: srcLane=%lu, result=0x%lx\n", srcLane, result);

    return NoFault;
}

std::string
SimtShuffle::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic << " " << registerName(destRegIdx)
       << ", " << registerName(srcRegIdx1)
       << ", " << registerName(srcRegIdx2);
    return ss.str();
}

// SimtGlobalThreadId implementation
SimtGlobalThreadId::SimtGlobalThreadId(ExtMachInst machInst)
    : SimtInst("simt.gtid", machInst, No_OpClass)
{
    destRegIdx = intRegClass[machInst.rd];
    setDestRegIdx(_numDestRegs++, destRegIdx);
}

Fault
SimtGlobalThreadId::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    uint64_t gtid = 0;

    // Calculate global thread ID from SimtContext
    ThreadContext *tc = xc->tcBase();
    ISA *isa = dynamic_cast<ISA*>(tc->getIsaPtr());
    if (isa && isa->getEnableSimt()) {
        SimtContext *ctx = isa->getSimtContext();
        if (ctx && ctx->isSimtMode()) {
            uint32_t laneId = ctx->getCurrentLaneId();
            gtid = ctx->getGlobalThreadId(laneId);
        }
    }

    xc->setRegOperand(this, 0, gtid);
    DPRINTF(SIMT, "simt.gtid: gtid=%lu\n", gtid);

    return NoFault;
}

std::string
SimtGlobalThreadId::generateDisassembly(Addr pc,
    const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic << " " << registerName(destRegIdx);
    return ss.str();
}

} // namespace RiscvISA
} // namespace gem5
