# SIMT GEMM Test Assembly
# Matrix multiplication: C = A * B
#
# SIMT Instructions use custom-0 opcode (0x0B)
# This test demonstrates SIMT parallel execution for GEMM

.section .data
.align 8

# Matrix dimensions
.equ M, 256
.equ N, 256
.equ K, 256
.equ TILE_SIZE, 16

# Test matrices (small for simulation)
matrix_A:
    .rept M * K
    .word 0x3F800000    # 1.0f in IEEE 754
    .endr

matrix_B:
    .rept K * N
    .word 0x3F800000    # 1.0f in IEEE 754
    .endr

matrix_C:
    .rept M * N
    .word 0x00000000    # 0.0f
    .endr

# Thread configuration
num_threads:
    .word M * N         # One thread per output element

kernel_pc:
    .dword gemm_kernel

# Results
test_passed:
    .word 0

.section .text
.globl _start

# ============================================================
# SIMT Instruction Macros
# ============================================================

# simt.enter rd, rs1, rs2 - Enter SIMT mode
# opcode=0x0B, funct3=0x0, funct7=0x00
.macro simt_enter rd, rs1, rs2
    .word (0x00 << 25) | (\rs2 << 20) | (\rs1 << 15) | (0x0 << 12) | (\rd << 7) | 0x0B
.endm

# simt.exit - Exit SIMT mode
.macro simt_exit
    .word (0x01 << 25) | (0x0 << 12) | 0x0B
.endm

# simt.barrier imm - Barrier synchronization
.macro simt_barrier imm
    .word (0x02 << 25) | (0x0 << 12) | (\imm << 7) | 0x0B
.endm

# simt.laneid rd - Get lane ID
.macro simt_laneid rd
    .word (0x00 << 25) | (0x2 << 12) | (\rd << 7) | 0x0B
.endm

# simt.warpid rd - Get warp ID
.macro simt_warpid rd
    .word (0x01 << 25) | (0x2 << 12) | (\rd << 7) | 0x0B
.endm

# simt.gtid rd - Get global thread ID
.macro simt_gtid rd
    .word (0x03 << 25) | (0x2 << 12) | (\rd << 7) | 0x0B
.endm

# simt.activemask rd - Get active thread mask
.macro simt_activemask rd
    .word (0x02 << 25) | (0x2 << 12) | (\rd << 7) | 0x0B
.endm

# simt.blockid rd - Get block ID
.macro simt_blockid rd
    .word (0x00 << 25) | (0x4 << 12) | (\rd << 7) | 0x0B
.endm

# simt.blockdim rd - Get block dimension
.macro simt_blockdim rd
    .word (0x01 << 25) | (0x4 << 12) | (\rd << 7) | 0x0B
.endm

# ============================================================
# Main Entry Point
# ============================================================
_start:
    # Initialize stack pointer
    la sp, stack_top

    # Load kernel parameters
    la a0, gemm_kernel      # a0 = kernel PC
    li a1, M * N            # a1 = num threads (M*N)

    # Enter SIMT mode
    # simt.enter ra, a0, a1
    simt_enter 1, 10, 11    # rd=ra(1), rs1=a0(10), rs2=a1(11)

    # Kernel executes here for all threads...
    # (In simulation, this falls through)

    j kernel_done

# ============================================================
# GEMM Kernel - executed by each SIMT thread
# ============================================================
gemm_kernel:
    # Save callee-saved registers
    addi sp, sp, -64
    sd ra, 56(sp)
    sd s0, 48(sp)
    sd s1, 40(sp)
    sd s2, 32(sp)
    sd s3, 24(sp)
    sd s4, 16(sp)
    sd s5, 8(sp)
    sd s6, 0(sp)

    # Get global thread ID
    simt_gtid 10            # a0 = gtid

    # Calculate row and column
    # row = gtid / N
    # col = gtid % N
    li t0, N
    divu s0, a0, t0         # s0 = row = gtid / N
    remu s1, a0, t0         # s1 = col = gtid % N

    # Bounds check
    li t0, M
    bgeu s0, t0, kernel_exit    # if row >= M, exit
    li t0, N
    bgeu s1, t0, kernel_exit    # if col >= N, exit

    # Load matrix base addresses
    la s2, matrix_A         # s2 = &A[0]
    la s3, matrix_B         # s3 = &B[0]
    la s4, matrix_C         # s4 = &C[0]

    # Initialize sum = 0.0f
    fmv.w.x fs0, zero       # fs0 = sum = 0.0

    # Calculate A row offset: row * K * 4 (4 bytes per float)
    li t0, K
    mul t1, s0, t0          # t1 = row * K
    slli t1, t1, 2          # t1 = row * K * 4
    add s5, s2, t1          # s5 = &A[row * K]

    # Calculate C element offset: (row * N + col) * 4
    li t0, N
    mul t1, s0, t0          # t1 = row * N
    add t1, t1, s1          # t1 = row * N + col
    slli t1, t1, 2          # t1 = (row * N + col) * 4
    add s6, s4, t1          # s6 = &C[row * N + col]

    # Main loop: for k = 0 to K-1
    li t2, 0                # t2 = k = 0
    li t3, K                # t3 = K

gemm_loop:
    bge t2, t3, gemm_loop_end

    # Load A[row][k] = A[row * K + k]
    slli t4, t2, 2          # t4 = k * 4
    add t4, s5, t4          # t4 = &A[row * K + k]
    flw ft0, 0(t4)          # ft0 = A[row][k]

    # Load B[k][col] = B[k * N + col]
    li t5, N
    mul t5, t2, t5          # t5 = k * N
    add t5, t5, s1          # t5 = k * N + col
    slli t5, t5, 2          # t5 = (k * N + col) * 4
    add t5, s3, t5          # t5 = &B[k * N + col]
    flw ft1, 0(t5)          # ft1 = B[k][col]

    # sum += A[row][k] * B[k][col]
    fmadd.s fs0, ft0, ft1, fs0  # fs0 = ft0 * ft1 + fs0

    # k++
    addi t2, t2, 1
    j gemm_loop

gemm_loop_end:
    # Store result: C[row][col] = sum
    fsw fs0, 0(s6)

kernel_exit:
    # Restore callee-saved registers
    ld s6, 0(sp)
    ld s5, 8(sp)
    ld s4, 16(sp)
    ld s3, 24(sp)
    ld s2, 32(sp)
    ld s1, 40(sp)
    ld s0, 48(sp)
    ld ra, 56(sp)
    addi sp, sp, 64

    ret

# ============================================================
# Kernel completion and verification
# ============================================================
kernel_done:
    # Exit SIMT mode
    simt_exit

    # Verify results
    # Expected: C[i][j] = K (since A and B are all 1.0)
    la t0, matrix_C
    li t1, M * N            # number of elements
    li t2, 0                # counter
    li t3, 0                # error count

    # Expected value: K.0 in IEEE 754
    # K = 256 = 0x43800000
    li t4, 0x43800000

verify_loop:
    bge t2, t1, verify_done

    lw t5, 0(t0)            # load C[i]
    bne t5, t4, verify_error

    addi t0, t0, 4
    addi t2, t2, 1
    j verify_loop

verify_error:
    addi t3, t3, 1          # error count++
    addi t0, t0, 4
    addi t2, t2, 1
    j verify_loop

verify_done:
    # Store result
    la t0, test_passed
    beqz t3, test_success
    li t1, 0
    sw t1, 0(t0)
    j test_exit

test_success:
    li t1, 1
    sw t1, 0(t0)

test_exit:
    # Exit with error count as return code
    mv a0, t3
    li a7, 93               # exit syscall
    ecall

# ============================================================
# Stack
# ============================================================
.section .bss
.align 8
stack_bottom:
    .space 4096
stack_top:
