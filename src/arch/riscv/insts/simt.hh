/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT instruction classes for RISC-V
 */

#ifndef __ARCH_RISCV_INSTS_SIMT_HH__
#define __ARCH_RISCV_INSTS_SIMT_HH__

#include <string>

#include "arch/riscv/insts/static_inst.hh"
#include "arch/riscv/simt/simt_context.hh"
#include "cpu/exec_context.hh"
#include "cpu/static_inst.hh"

namespace gem5
{

namespace RiscvISA
{

/**
 * Base class for SIMT instructions
 */
class SimtInst : public RiscvStaticInst
{
  protected:
    SimtInst(const char *mnem, ExtMachInst _machInst, OpClass __opClass)
        : RiscvStaticInst(mnem, _machInst, __opClass)
    {}

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

/**
 * SIMT mode enter instruction
 * simt.enter rd, rs1, rs2
 * rd: return address (for exit)
 * rs1: kernel entry PC
 * rs2: number of threads
 */
class SimtEnter : public SimtInst
{
  private:
    RegId srcRegIdx1;
    RegId srcRegIdx2;
    RegId destRegIdx;

  public:
    SimtEnter(ExtMachInst machInst);

    Fault execute(ExecContext *xc, trace::InstRecord *traceData) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

/**
 * SIMT mode exit instruction
 * simt.exit
 * Returns to scalar mode
 */
class SimtExit : public SimtInst
{
  public:
    SimtExit(ExtMachInst machInst);

    Fault execute(ExecContext *xc, trace::InstRecord *traceData) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

/**
 * SIMT barrier instruction
 * simt.barrier imm
 * Synchronizes all threads in current warp/block
 */
class SimtBarrier : public SimtInst
{
  private:
    uint32_t barrierId;

  public:
    SimtBarrier(ExtMachInst machInst);

    Fault execute(ExecContext *xc, trace::InstRecord *traceData) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

/**
 * SIMT diverge instruction (push divergence)
 * simt.diverge rs1, rs2
 * rs1: condition mask
 * rs2: reconvergence PC
 */
class SimtDiverge : public SimtInst
{
  private:
    RegId srcRegIdx1;
    RegId srcRegIdx2;

  public:
    SimtDiverge(ExtMachInst machInst);

    Fault execute(ExecContext *xc, trace::InstRecord *traceData) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

/**
 * SIMT reconverge instruction (pop divergence)
 * simt.join
 * Pops divergence stack and reconverges threads
 */
class SimtJoin : public SimtInst
{
  public:
    SimtJoin(ExtMachInst machInst);

    Fault execute(ExecContext *xc, trace::InstRecord *traceData) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

/**
 * Read SIMT lane ID
 * simt.laneid rd
 * Reads current thread's lane ID within warp
 */
class SimtLaneId : public SimtInst
{
  private:
    RegId destRegIdx;

  public:
    SimtLaneId(ExtMachInst machInst);

    Fault execute(ExecContext *xc, trace::InstRecord *traceData) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

/**
 * Read SIMT warp ID
 * simt.warpid rd
 * Reads current warp ID
 */
class SimtWarpId : public SimtInst
{
  private:
    RegId destRegIdx;

  public:
    SimtWarpId(ExtMachInst machInst);

    Fault execute(ExecContext *xc, trace::InstRecord *traceData) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

/**
 * Read active mask
 * simt.activemask rd
 * Reads current active thread mask
 */
class SimtActiveMask : public SimtInst
{
  private:
    RegId destRegIdx;

  public:
    SimtActiveMask(ExtMachInst machInst);

    Fault execute(ExecContext *xc, trace::InstRecord *traceData) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

/**
 * SIMT vote instruction
 * simt.vote.all rd, rs1  - returns 1 if all active threads have rs1 != 0
 * simt.vote.any rd, rs1  - returns 1 if any active thread has rs1 != 0
 * simt.vote.uni rd, rs1  - returns 1 if all active threads have same rs1 value
 */
class SimtVote : public SimtInst
{
  public:
    enum VoteType { VOTE_ALL, VOTE_ANY, VOTE_UNI };

  private:
    VoteType voteType;
    RegId srcRegIdx;
    RegId destRegIdx;

  public:
    SimtVote(ExtMachInst machInst, VoteType type);

    Fault execute(ExecContext *xc, trace::InstRecord *traceData) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

/**
 * SIMT shuffle instruction
 * simt.shfl rd, rs1, rs2
 * Exchanges data between threads in a warp
 * rd = value from thread rs2 of source rs1
 */
class SimtShuffle : public SimtInst
{
  private:
    RegId srcRegIdx1;
    RegId srcRegIdx2;
    RegId destRegIdx;

  public:
    SimtShuffle(ExtMachInst machInst);

    Fault execute(ExecContext *xc, trace::InstRecord *traceData) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

/**
 * Read global thread ID
 * simt.gtid rd
 * Returns the global thread ID across all warps and blocks
 */
class SimtGlobalThreadId : public SimtInst
{
  private:
    RegId destRegIdx;

  public:
    SimtGlobalThreadId(ExtMachInst machInst);

    Fault execute(ExecContext *xc, trace::InstRecord *traceData) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

} // namespace RiscvISA
} // namespace gem5

#endif // __ARCH_RISCV_INSTS_SIMT_HH__
