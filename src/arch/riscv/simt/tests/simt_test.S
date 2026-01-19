# SIMT Extension Test Assembly
# Copyright (c) 2024 gem5 SIMT Extension
#
# This file contains test code for SIMT instructions.
# SIMT instructions use custom-0 opcode space (opcode = 0x0B, i.e., 0000_1011)
#
# Instruction encoding format:
#   funct7[31:25] | rs2[24:20] | rs1[19:15] | funct3[14:12] | rd[11:7] | opcode[6:0]
#
# SIMT Instructions:
# ==================
# Mode Control (funct3=0x0):
#   simt.enter rd, rs1, rs2  - Enter SIMT mode (funct7=0x00)
#   simt.exit                - Exit SIMT mode (funct7=0x01)
#   simt.barrier imm         - Barrier sync (funct7=0x02)
#
# Divergence Control (funct3=0x1):
#   simt.diverge rs1, rs2    - Push divergence (funct7=0x00)
#   simt.join                - Reconverge (funct7=0x01)
#
# Thread ID (funct3=0x2):
#   simt.laneid rd           - Get lane ID (funct7=0x00)
#   simt.warpid rd           - Get warp ID (funct7=0x01)
#   simt.activemask rd       - Get active mask (funct7=0x02)
#   simt.gtid rd             - Get global thread ID (funct7=0x03)
#
# Warp Primitives (funct3=0x3):
#   simt.vote.all rd, rs1    - Vote all (funct7=0x00)
#   simt.vote.any rd, rs1    - Vote any (funct7=0x01)
#   simt.vote.uni rd, rs1    - Vote uniform (funct7=0x02)
#   simt.shfl rd, rs1, rs2   - Shuffle (funct7=0x03)
#
# Block/Grid Config (funct3=0x4):
#   simt.blockid rd          - Get block ID (funct7=0x00)
#   simt.blockdim rd         - Get block dimensions (funct7=0x01)
#   simt.griddim rd          - Get grid dimensions (funct7=0x02)
#
# Mode Switching (funct3=0x5):
#   simt.torvv               - Switch SIMT->RVV (funct7=0x00)
#   rvv.tosimt               - Switch RVV->SIMT (funct7=0x01)
#   simt.getmode rd          - Get current mode (funct7=0x02)
#
# CSR Access (funct3=0x6):
#   simt.csrr rd, csr        - Read SIMT CSR (funct7=0x00)
#   simt.csrw csr, rs1       - Write SIMT CSR (funct7=0x01)
#
# Shared Memory (funct3=0x7):
#   simt.sld rd, rs1, imm    - Load byte (funct7=0x00)
#   simt.sst rs2, rs1, imm   - Store byte (funct7=0x01)
#   simt.sldw rd, rs1, imm   - Load word (funct7=0x02)
#   simt.sstw rs2, rs1, imm  - Store word (funct7=0x03)

.section .text
.globl _start

# Macro definitions for SIMT instructions
# Since these are custom instructions, we encode them manually

# simt.enter rd, rs1, rs2
# opcode=0x0B, funct3=0x0, funct7=0x00
.macro simt_enter rd, rs1, rs2
    .word (0x00 << 25) | (\rs2 << 20) | (\rs1 << 15) | (0x0 << 12) | (\rd << 7) | 0x0B
.endm

# simt.exit
# opcode=0x0B, funct3=0x0, funct7=0x01
.macro simt_exit
    .word (0x01 << 25) | (0 << 20) | (0 << 15) | (0x0 << 12) | (0 << 7) | 0x0B
.endm

# simt.barrier imm
# opcode=0x0B, funct3=0x0, funct7=0x02
.macro simt_barrier imm
    .word (0x02 << 25) | (0 << 20) | (0 << 15) | (0x0 << 12) | (\imm << 7) | 0x0B
.endm

# simt.laneid rd
# opcode=0x0B, funct3=0x2, funct7=0x00
.macro simt_laneid rd
    .word (0x00 << 25) | (0 << 20) | (0 << 15) | (0x2 << 12) | (\rd << 7) | 0x0B
.endm

# simt.warpid rd
# opcode=0x0B, funct3=0x2, funct7=0x01
.macro simt_warpid rd
    .word (0x01 << 25) | (0 << 20) | (0 << 15) | (0x2 << 12) | (\rd << 7) | 0x0B
.endm

# simt.activemask rd
# opcode=0x0B, funct3=0x2, funct7=0x02
.macro simt_activemask rd
    .word (0x02 << 25) | (0 << 20) | (0 << 15) | (0x2 << 12) | (\rd << 7) | 0x0B
.endm

# simt.gtid rd
# opcode=0x0B, funct3=0x2, funct7=0x03
.macro simt_gtid rd
    .word (0x03 << 25) | (0 << 20) | (0 << 15) | (0x2 << 12) | (\rd << 7) | 0x0B
.endm

# simt.vote.all rd, rs1
# opcode=0x0B, funct3=0x3, funct7=0x00
.macro simt_vote_all rd, rs1
    .word (0x00 << 25) | (0 << 20) | (\rs1 << 15) | (0x3 << 12) | (\rd << 7) | 0x0B
.endm

# simt.shfl rd, rs1, rs2
# opcode=0x0B, funct3=0x3, funct7=0x03
.macro simt_shfl rd, rs1, rs2
    .word (0x03 << 25) | (\rs2 << 20) | (\rs1 << 15) | (0x3 << 12) | (\rd << 7) | 0x0B
.endm

# simt.getmode rd
# opcode=0x0B, funct3=0x5, funct7=0x02
.macro simt_getmode rd
    .word (0x02 << 25) | (0 << 20) | (0 << 15) | (0x5 << 12) | (\rd << 7) | 0x0B
.endm

_start:
    # Test 1: Check initial mode (should be SCALAR = 0)
    simt_getmode 10        # t5 = current mode

    # Test 2: Enter SIMT mode with 32 threads
    la a0, kernel_start    # a0 = kernel PC
    li a1, 32              # a1 = num threads
    simt_enter 1, 10, 11   # ra = return addr, enter SIMT

kernel_start:
    # Test 3: Get thread IDs
    simt_laneid 12         # t0 = lane ID
    simt_warpid 13         # t1 = warp ID
    simt_gtid 14           # t2 = global thread ID
    simt_activemask 15     # t3 = active mask

    # Test 4: Barrier synchronization
    simt_barrier 0

    # Test 5: Vote operations
    li t4, 1
    simt_vote_all 16, 29   # t4 = vote all

    # Test 6: Exit SIMT mode
    simt_exit

    # Test 7: Check mode after exit (should be SCALAR = 0)
    simt_getmode 17        # a7 = current mode

    # End test
    li a7, 93              # exit syscall
    li a0, 0               # exit code 0
    ecall

.section .data
test_data:
    .word 0x12345678
    .word 0xDEADBEEF
