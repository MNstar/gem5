# gem5 SIMT Extension Documentation

本文档记录了gem5中SIMT（Single Instruction Multiple Threads）扩展的所有增加和改动。

## 概述

SIMT扩展为gem5添加了GPU风格的并行执行能力，包括：
- 59条SIMT专用指令
- SimtGPU SimObject（类似O3CPU的GPU架构）
- GPU执行上下文和驱动
- Warp调度和执行
- 共享内存支持
- 测试用例（GEMM 256x256）

---

## 1. SIMT指令集实现

### 1.1 新增文件

#### `src/arch/riscv/insts/simt.hh`
SIMT指令基类定义，包括：
- `SimtOp` - SIMT指令基类
- `SimtWarpOp` - Warp级别操作
- `SimtSyncOp` - 同步操作
- `SimtShflOp` - Shuffle操作
- `SimtVoteOp` - 投票操作
- `SimtMemOp` - 共享内存操作

#### `src/arch/riscv/insts/simt.cc`
SIMT指令实现，包括59条指令的execute方法。

#### `src/arch/riscv/isa/formats/simt.isa`
SIMT指令格式定义，包括指令编码和解码逻辑。

### 1.2 修改文件

#### `src/arch/riscv/isa/decoder.isa`
添加SIMT指令解码入口，opcode 0x0b。

#### `src/arch/riscv/isa/formats/formats.isa`
包含simt.isa格式文件。

#### `src/arch/riscv/insts/SConscript`
添加simt.cc源文件。

#### `src/arch/riscv/SConscript`
添加SIMT相关源文件和头文件。

#### `src/arch/riscv/isa.hh` / `src/arch/riscv/isa.cc`
添加SIMT扩展支持标志和初始化。

### 1.3 指令列表 (59条)

**线程管理指令 (4条)**
| 指令 | 功能 |
|------|------|
| simt.enter | 进入SIMT模式 |
| simt.exit | 退出SIMT模式 |
| simt.tid | 获取线程ID |
| simt.ntid | 获取线程总数 |

**Warp操作指令 (8条)**
| 指令 | 功能 |
|------|------|
| simt.laneid | 获取lane ID |
| simt.warpid | 获取warp ID |
| simt.warpsz | 获取warp大小 |
| simt.nwarp | 获取warp总数 |
| simt.activemask | 获取活跃掩码 |
| simt.lanemask.lt/le/gt/ge | 获取lane掩码 |

**同步指令 (4条)**
| 指令 | 功能 |
|------|------|
| simt.bar | 屏障同步 |
| simt.bar.warp | Warp内同步 |
| simt.syncthreads | 线程同步 |
| simt.membar | 内存屏障 |

**投票指令 (4条)**
| 指令 | 功能 |
|------|------|
| simt.vote.all | 所有线程投票 |
| simt.vote.any | 任意线程投票 |
| simt.vote.uni | 统一投票 |
| simt.vote.ballot | 投票结果掩码 |

**Shuffle指令 (8条)**
| 指令 | 功能 |
|------|------|
| simt.shfl.idx | 按索引shuffle |
| simt.shfl.up | 向上shuffle |
| simt.shfl.down | 向下shuffle |
| simt.shfl.xor | XOR shuffle |
| simt.shfl.sync.* | 同步版本 |

**共享内存指令 (8条)**
| 指令 | 功能 |
|------|------|
| simt.ld.shared.b/h/w/d | 共享内存加载 |
| simt.st.shared.b/h/w/d | 共享内存存储 |

**原子操作指令 (8条)**
| 指令 | 功能 |
|------|------|
| simt.atom.add/sub/and/or/xor | 原子算术操作 |
| simt.atom.min/max/exch/cas | 原子比较操作 |

**归约操作指令 (4条)**
| 指令 | 功能 |
|------|------|
| simt.reduce.add/max/min/and | 归约操作 |

**分支控制指令 (4条)**
| 指令 | 功能 |
|------|------|
| simt.bra | 条件分支 |
| simt.diverge | 分歧 |
| simt.converge | 汇聚 |
| simt.ret | 返回 |

**计算指令 (7条)**
| 指令 | 功能 |
|------|------|
| simt.mad/fma | 乘加运算 |
| simt.dp4/dp2 | 点积运算 |
| simt.sqrt/rsqrt/rcp | 特殊函数 |

---

## 2. SIMT运行时框架

### 2.1 新增文件

#### `src/arch/riscv/simt/simt_context.hh` / `.cc`
SIMT执行上下文，管理线程状态。

#### `src/arch/riscv/simt/simt_exec_context.hh` / `.cc`
SIMT执行上下文接口。

#### `src/arch/riscv/simt/simt_unit.hh` / `.cc`
SIMT执行单元，管理warp执行。

#### `src/arch/riscv/simt/warp.hh` / `.cc`
Warp状态和执行逻辑。

#### `src/arch/riscv/simt/warp_scheduler.hh` / `.cc`
Warp调度器，支持多种调度策略：
- Round Robin
- Greedy Then Oldest (GTO)
- Two Level

#### `src/arch/riscv/simt/shared_memory.hh`
共享内存管理。

#### `src/arch/riscv/simt/nested_kernel.hh`
嵌套kernel支持。

#### `src/arch/riscv/simt/simt_stats.hh`
SIMT统计信息。

#### `src/arch/riscv/simt/SConscript`
SIMT模块构建配置。

---

## 3. SimtGPU SimObject

### 3.1 GPU核心文件

#### `src/gpu/simt/SimtGPU.py`
Python SimObject定义：
- `SimtSM` - Streaming Multiprocessor
- `SimtGPU` - 主GPU对象
- `SimtGPUConfig` - 预定义配置（small/medium/large）

参数包括：
- SM数量、Warp大小、每SM最大Warp数
- 共享内存大小、L1/L2缓存配置
- 调度策略、内存合并策略

#### `src/gpu/simt/gpu.hh` / `.cc`
GPU SimObject C++实现：
- Kernel启动和管理
- Block调度到SM
- 内存端口
- 统计信息

#### `src/gpu/simt/streaming_multiprocessor.hh` / `.cc`
SM实现：
- Warp管理和调度
- 共享内存访问
- 执行逻辑

### 3.2 GPU执行上下文

#### `src/gpu/simt/gpu_exec_context.hh` / `.cc`
GPU执行上下文：
- `GPUThreadState` - 线程状态
- `GPUWarpState` - Warp状态（含分歧栈）
- `GPUBlockState` - Block状态（含共享内存）
- `GPUKernelState` - Kernel状态
- `GPUExecContext` - 执行上下文管理

功能：
- Kernel启动/同步
- 线程/Warp/Block管理
- 投票和Shuffle操作
- 共享内存访问
- 分歧处理

#### `src/gpu/simt/gpu_driver.hh` / `.cc`
GPU驱动（单例）：
- CPU-GPU桥接
- simt.enter时启动kernel
- simt.exit时同步
- 提供线程ID查询
- 支持warp操作

#### `src/gpu/simt/SConscript`
GPU模块构建配置，定义调试标志：
- SimtGpuCore
- SimtGpuSM
- SimtGpuWarp
- SimtGpuMem

#### `src/gpu/SConscript`
GPU父目录构建配置。

---

## 4. 配置脚本

### 4.1 新增脚本

#### `configs/example/gpu_gemm_test.py`
GPU GEMM测试脚本，使用SimtGPU运行矩阵乘法测试。

#### `configs/example/gpu_se.py`
GPU SE模式脚本，类似se.py但支持GPU配置。

#### `configs/example/simt_gpu_config.py`
GPU配置助手，提供预定义配置。

---

## 5. 测试用例

### 5.1 GEMM测试

#### `src/arch/riscv/simt/tests/gemm_simt.c`
GEMM 256x256测试程序源码。

#### `src/arch/riscv/simt/tests/gemm256`
编译后的GEMM测试二进制。

#### `src/arch/riscv/simt/tests/run_gemm_test.py`
GEMM测试运行脚本。

### 5.2 运行测试

```bash
# 运行GEMM 256x256测试
./build/RISCV/gem5.opt configs/deprecated/example/se.py \
    --cmd=./src/arch/riscv/simt/tests/gemm256

# 带调试输出
./build/RISCV/gem5.opt --debug-flags=SIMT,SimtGpuCore \
    configs/deprecated/example/se.py \
    --cmd=./src/arch/riscv/simt/tests/gemm256
```

### 5.3 测试结果

```
=== SIMT GEMM 256x256 Test ===
Matrix size: 256x256 x 256x256 = 256x256
Total elements: 65536
simt.enter executed - SIMT mode entry
  Processing thread 0/65536
  Processing thread 16384/65536
  Processing thread 32768/65536
  Processing thread 49152/65536
simt.exit executed - SIMT mode exit
*** GEMM TEST PASSED ***
```

---

## 6. 目录结构

```
gem5/
├── src/
│   ├── arch/riscv/
│   │   ├── insts/
│   │   │   ├── simt.hh          # SIMT指令头文件
│   │   │   └── simt.cc          # SIMT指令实现
│   │   ├── isa/
│   │   │   ├── formats/
│   │   │   │   └── simt.isa     # SIMT指令格式
│   │   │   └── decoder.isa      # 修改：添加SIMT解码
│   │   └── simt/
│   │       ├── simt_context.hh/cc
│   │       ├── simt_exec_context.hh/cc
│   │       ├── simt_unit.hh/cc
│   │       ├── warp.hh/cc
│   │       ├── warp_scheduler.hh/cc
│   │       ├── shared_memory.hh
│   │       ├── nested_kernel.hh
│   │       ├── simt_stats.hh
│   │       ├── SConscript
│   │       └── tests/
│   │           ├── gemm_simt.c
│   │           ├── gemm256
│   │           └── run_gemm_test.py
│   └── gpu/
│       ├── SConscript
│       └── simt/
│           ├── SimtGPU.py
│           ├── gpu.hh/cc
│           ├── streaming_multiprocessor.hh/cc
│           ├── gpu_exec_context.hh/cc
│           ├── gpu_driver.hh/cc
│           └── SConscript
└── configs/example/
    ├── gpu_gemm_test.py
    ├── gpu_se.py
    └── simt_gpu_config.py
```

---

## 7. 编译

```bash
# 编译gem5 RISCV版本
scons build/RISCV/gem5.opt -j$(nproc)
```

---

## 8. 调试标志

| 标志 | 描述 |
|------|------|
| SIMT | SIMT指令执行调试 |
| SimtGpuCore | GPU核心调试 |
| SimtGpuSM | SM调试 |
| SimtGpuWarp | Warp执行调试 |
| SimtGpuMem | GPU内存调试 |

```bash
# 使用调试标志
./build/RISCV/gem5.opt --debug-flags=SIMT,SimtGpuCore ...
```

---

## 9. 后续开发

1. **完全GPU驱动执行** - 让SimtGPU的SM完全接管simt.enter后的代码执行
2. **内存合并优化** - 实现完整的内存合并逻辑
3. **Tensor Core** - 添加矩阵运算加速单元
4. **多GPU支持** - 支持多个GPU协同工作
5. **更多测试** - 卷积、归约等GPU典型workload

---

*文档生成时间: 2026-01-19*
