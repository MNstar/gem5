# RISC-V SIMT Extension for gem5

## Overview

This extension implements a Single Instruction Multiple Threads (SIMT) execution model for RISC-V in gem5, inspired by GPU architectures like NVIDIA CUDA and the Ventus GPGPU project.

## Architecture

### Execution Modes

The system supports three execution modes:
- **SCALAR**: Traditional single-threaded execution
- **SIMT**: GPU-style multi-threaded execution with warps
- **RVV**: RISC-V Vector extension mode

### Key Components

| Component | File | Description |
|-----------|------|-------------|
| Warp | `warp.hh/cc` | Thread group abstraction with divergence stack |
| WarpScheduler | `warp_scheduler.hh/cc` | Warp scheduling (Round-Robin, GTO) |
| SimtContext | `simt_context.hh/cc` | Execution mode management |
| SimtExecContext | `simt_exec_context.hh/cc` | Per-lane execution wrapper |
| SIMT Instructions | `insts/simt.hh/cc` | Instruction implementations |

### Warp Model

- Default warp size: 32 threads
- Maximum warps per core: 64
- Per-thread register state
- Divergence stack for branch handling (max depth: 32)
- Barrier synchronization support

## Instruction Set

SIMT instructions use **custom-0 opcode** (0x0B).

### Encoding Format
```
funct7[31:25] | rs2[24:20] | rs1[19:15] | funct3[14:12] | rd[11:7] | opcode[6:0]
```

### Instructions by Category

#### Mode Control (funct3=0x0)
| Instruction | funct7 | Description |
|-------------|--------|-------------|
| simt.enter rd, rs1, rs2 | 0x00 | Enter SIMT mode |
| simt.exit | 0x01 | Exit SIMT mode |
| simt.barrier imm | 0x02 | Barrier synchronization |

#### Divergence Control (funct3=0x1)
| Instruction | funct7 | Description |
|-------------|--------|-------------|
| simt.diverge rs1, rs2 | 0x00 | Push divergence |
| simt.join | 0x01 | Reconverge threads |

#### Thread ID Queries (funct3=0x2)
| Instruction | funct7 | Description |
|-------------|--------|-------------|
| simt.laneid rd | 0x00 | Get lane ID within warp |
| simt.warpid rd | 0x01 | Get warp ID |
| simt.activemask rd | 0x02 | Get active thread mask |
| simt.gtid rd | 0x03 | Get global thread ID |

#### Warp Primitives (funct3=0x3)
| Instruction | funct7 | Description |
|-------------|--------|-------------|
| simt.vote.all rd, rs1 | 0x00 | Vote: all active threads |
| simt.vote.any rd, rs1 | 0x01 | Vote: any active thread |
| simt.vote.uni rd, rs1 | 0x02 | Vote: uniform value |
| simt.shfl rd, rs1, rs2 | 0x03 | Shuffle between lanes |

#### Block/Grid Config (funct3=0x4)
| Instruction | funct7 | Description |
|-------------|--------|-------------|
| simt.blockid rd | 0x00 | Get block ID |
| simt.blockdim rd | 0x01 | Get block dimensions |
| simt.griddim rd | 0x02 | Get grid dimensions |

#### Mode Switching (funct3=0x5)
| Instruction | funct7 | Description |
|-------------|--------|-------------|
| simt.torvv | 0x00 | Switch SIMT to RVV |
| rvv.tosimt | 0x01 | Switch RVV to SIMT |
| simt.getmode rd | 0x02 | Get current mode |

#### SIMT CSR Access (funct3=0x6)
| Instruction | funct7 | Description |
|-------------|--------|-------------|
| simt.csrr rd, csr | 0x00 | Read SIMT CSR |
| simt.csrw csr, rs1 | 0x01 | Write SIMT CSR |

#### Shared Memory (funct3=0x7)
| Instruction | funct7 | Description |
|-------------|--------|-------------|
| simt.sld rd, rs1, imm | 0x00 | Load byte from shared mem |
| simt.sst rs2, rs1, imm | 0x01 | Store byte to shared mem |
| simt.sldw rd, rs1, imm | 0x02 | Load word from shared mem |
| simt.sstw rs2, rs1, imm | 0x03 | Store word to shared mem |

## SIMT CSRs

| CSR Index | Name | Description |
|-----------|------|-------------|
| 0x000 | SIMT_MODE | Current execution mode |
| 0x001 | SIMT_WARP_ID | Current warp ID |
| 0x002 | SIMT_LANE_ID | Current lane ID |
| 0x003 | SIMT_WARP_SIZE | Warp size (threads per warp) |
| 0x004 | SIMT_ACTIVE_MASK | Active thread mask |
| 0x005 | SIMT_RECONV_PC | Reconvergence PC |
| 0x006 | SIMT_NUM_THREADS | Total threads in block |
| 0x007 | SIMT_BLOCK_ID | Current block ID |
| 0x008 | SIMT_BLOCK_DIM | Block dimensions (packed) |
| 0x009 | SIMT_GRID_DIM | Grid dimensions (packed) |
| 0x00A | SIMT_SHARED_BASE | Shared memory base address |
| 0x00B | SIMT_SHARED_SIZE | Shared memory size |

## Building

The SIMT extension is built automatically with the RISC-V ISA:

```bash
scons build/RISCV/gem5.opt -j$(nproc)
```

## Debug Flags

- `SIMT` - General SIMT debugging
- `SIMTWarp` - Warp-level debugging
- `SIMTDivergence` - Divergence handling debugging

Enable with:
```bash
./build/RISCV/gem5.opt --debug-flags=SIMT ...
```

## Usage Example

```c
// Pseudo-code for SIMT kernel
void kernel() {
    // Enter SIMT mode
    asm volatile("simt.enter ra, %0, %1" : : "r"(kernel_pc), "r"(num_threads));
    
    // Get thread ID
    int tid;
    asm volatile("simt.gtid %0" : "=r"(tid));
    
    // Do parallel work
    data[tid] = compute(tid);
    
    // Synchronize
    asm volatile("simt.barrier 0");
    
    // Exit SIMT mode
    asm volatile("simt.exit");
}
```

## Files

```
src/arch/riscv/simt/
├── warp.hh/cc              # Warp abstraction
├── warp_scheduler.hh/cc    # Warp scheduling
├── simt_context.hh/cc      # Execution context
├── simt_exec_context.hh/cc # Per-lane execution
├── SConscript              # Build configuration
├── README.md               # This file
└── tests/
    └── simt_test.S         # Test assembly

src/arch/riscv/insts/
├── simt.hh                 # Instruction class definitions
└── simt.cc                 # Instruction implementations

src/arch/riscv/isa/formats/
└── simt.isa                # ISA format templates
```

## Testing

### Build Tests

```bash
cd src/arch/riscv/simt/tests
make all
```

### Run GEMM Test

```bash
# Basic run
make run-gemm

# With debug output
make run-debug

# Or manually:
./build/RISCV/gem5.opt --debug-flags=SIMT \
    configs/example/se.py --cmd=./gemm_simt
```

### Test Files

| File | Description |
|------|-------------|
| `gemm_simt.S` | GEMM matrix multiply assembly test |
| `gemm_simt.c` | GEMM C reference implementation |
| `simt_test.S` | Basic SIMT instruction test |
| `Makefile` | Build and run automation |

### Expected Output

```
Running GEMM test on gem5...
SIMT: simt.enter executed - SIMT mode entry
SIMT: Entered SIMT mode with 256 threads
SIMT: simt.gtid: gtid=0
...
SIMT: simt.exit executed - SIMT mode exit
GEMM Test PASSED!
```

## SIMT Instruction Summary

| Category | Instructions | Count |
|----------|--------------|-------|
| Mode Control | simt.enter, simt.exit, simt.barrier | 3 |
| Divergence | simt.diverge, simt.join | 2 |
| Thread ID | simt.laneid, simt.warpid, simt.activemask, simt.gtid | 4 |
| Warp Primitives | simt.vote.all/any/uni, simt.shfl | 4 |
| Block/Grid | simt.blockid, simt.blockdim, simt.griddim | 3 |
| Mode Switch | simt.torvv, rvv.tosimt, simt.getmode | 3 |
| CSR Access | simt.csrr, simt.csrw | 2 |
| Shared Memory | simt.sld, simt.sst, simt.sldw, simt.sstw | 4 |
| **Total** | | **25** |
