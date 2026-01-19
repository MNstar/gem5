# Copyright (c) 2024 gem5 SIMT Extension
# All rights reserved.
#
# SIMT GPU SimObject - Similar to O3CPU for GPU configuration

from m5.params import *
from m5.proxy import *
from m5.SimObject import SimObject
from m5.objects.ClockedObject import ClockedObject


class SimtSM(SimObject):
    """SIMT Streaming Multiprocessor (SM) - Similar to a CPU core"""
    type = "SimtSM"
    cxx_class = "gem5::simt::StreamingMultiprocessor"
    cxx_header = "gpu/simt/streaming_multiprocessor.hh"

    sm_id = Param.Unsigned(0, "SM ID")

    # Warp configuration
    warp_size = Param.Unsigned(32, "Number of threads per warp")
    max_warps_per_sm = Param.Unsigned(64, "Maximum warps per SM")
    max_threads_per_sm = Param.Unsigned(2048, "Maximum threads per SM")
    max_blocks_per_sm = Param.Unsigned(32, "Maximum thread blocks per SM")

    # Register file
    num_int_regs_per_sm = Param.Unsigned(65536, "Integer registers per SM")
    num_fp_regs_per_sm = Param.Unsigned(65536, "FP registers per SM")
    num_vec_regs_per_sm = Param.Unsigned(32768, "Vector registers per SM")

    # Execution units (lanes)
    num_lanes = Param.Unsigned(32, "Number of execution lanes (SIMD width)")
    num_int_units = Param.Unsigned(4, "Integer execution units")
    num_fp_units = Param.Unsigned(4, "FP execution units")
    num_sfu_units = Param.Unsigned(1, "Special function units")
    num_ldst_units = Param.Unsigned(1, "Load/store units")
    num_tensor_units = Param.Unsigned(0, "Tensor core units")

    # Pipeline configuration
    fetch_width = Param.Unsigned(2, "Warps fetched per cycle")
    issue_width = Param.Unsigned(2, "Warps issued per cycle")
    warp_scheduler_policy = Param.String("GTO", "Warp scheduling policy")

    # Latencies
    int_latency = Param.Cycles(1, "Integer ALU latency")
    fp_latency = Param.Cycles(4, "FP ALU latency")
    sfu_latency = Param.Cycles(8, "Special function latency")
    tensor_latency = Param.Cycles(16, "Tensor core latency")

    # Shared memory
    shared_mem_size = Param.MemorySize("48KiB", "Shared memory size per SM")
    shared_mem_banks = Param.Unsigned(32, "Number of shared memory banks")
    shared_mem_latency = Param.Cycles(1, "Shared memory access latency")

    # L1 cache configuration (per SM)
    l1_size = Param.MemorySize("128KiB", "L1 data cache size")
    l1_assoc = Param.Unsigned(4, "L1 cache associativity")
    l1_latency = Param.Cycles(28, "L1 cache hit latency")

    # Instruction cache
    icache_size = Param.MemorySize("32KiB", "Instruction cache size")
    icache_assoc = Param.Unsigned(4, "Instruction cache associativity")

    # Memory coalescing
    coalescing_policy = Param.String("IntraWarp", "Memory coalescing policy")
    coalescing_window = Param.Unsigned(32, "Coalescing window size")


class SimtGPU(ClockedObject):
    """SIMT GPU - Main GPU SimObject similar to O3CPU"""
    type = "SimtGPU"
    cxx_class = "gem5::simt::GPU"
    cxx_header = "gpu/simt/gpu.hh"

    # GPU identification
    gpu_id = Param.Unsigned(0, "GPU device ID")
    gpu_name = Param.String("SimtGPU", "GPU name")

    # SM (Streaming Multiprocessor) configuration
    num_sms = Param.Unsigned(16, "Number of Streaming Multiprocessors")
    sm = VectorParam.SimtSM([], "Streaming Multiprocessors")

    # Global configuration
    warp_size = Param.Unsigned(32, "Threads per warp")
    max_threads_per_block = Param.Unsigned(1024, "Maximum threads per block")
    max_blocks_per_grid = Param.Unsigned(65535, "Maximum blocks per grid")

    # Memory system
    global_mem_size = Param.MemorySize("4GiB", "Global memory size")
    constant_mem_size = Param.MemorySize("64KiB", "Constant memory size")
    texture_mem_size = Param.MemorySize("0B", "Texture memory size")

    # L2 cache (shared across SMs)
    l2_size = Param.MemorySize("4MiB", "L2 cache size")
    l2_assoc = Param.Unsigned(16, "L2 cache associativity")
    l2_latency = Param.Cycles(200, "L2 cache hit latency")
    num_l2_banks = Param.Unsigned(8, "Number of L2 banks")

    # Memory interface
    mem_bus_width = Param.Unsigned(256, "Memory bus width in bits")
    mem_clock = Param.Frequency("1GHz", "Memory clock frequency")

    # Kernel execution
    max_concurrent_kernels = Param.Unsigned(32, "Max concurrent kernels")
    max_pending_kernel_launches = Param.Unsigned(128, "Max pending launches")

    # Memory ports
    dcache_port = RequestPort("Data cache port to L2/memory")
    icache_port = RequestPort("Instruction cache port")

    # System connection
    system = Param.System(Parent.any, "System object")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Auto-create SMs if not provided
        if not self.sm:
            self.sm = [SimtSM(sm_id=i) for i in range(self.num_sms)]


class SimtGPUConfig:
    """Helper class for common GPU configurations"""

    @staticmethod
    def create_small_gpu(num_sms=4, warp_size=32):
        """Create a small GPU configuration for testing"""
        gpu = SimtGPU(
            gpu_name="SmallSimtGPU",
            num_sms=num_sms,
            warp_size=warp_size,
            l2_size="1MiB",
            global_mem_size="1GiB",
        )
        gpu.sm = [
            SimtSM(
                sm_id=i,
                warp_size=warp_size,
                max_warps_per_sm=32,
                num_lanes=warp_size,
                shared_mem_size="16KiB",
                l1_size="32KiB",
            )
            for i in range(num_sms)
        ]
        return gpu

    @staticmethod
    def create_medium_gpu(num_sms=16, warp_size=32):
        """Create a medium GPU configuration"""
        gpu = SimtGPU(
            gpu_name="MediumSimtGPU",
            num_sms=num_sms,
            warp_size=warp_size,
            l2_size="4MiB",
            global_mem_size="4GiB",
        )
        gpu.sm = [
            SimtSM(
                sm_id=i,
                warp_size=warp_size,
                max_warps_per_sm=64,
                num_lanes=warp_size,
                shared_mem_size="48KiB",
                l1_size="128KiB",
            )
            for i in range(num_sms)
        ]
        return gpu

    @staticmethod
    def create_large_gpu(num_sms=64, warp_size=32):
        """Create a large GPU configuration"""
        gpu = SimtGPU(
            gpu_name="LargeSimtGPU",
            num_sms=num_sms,
            warp_size=warp_size,
            l2_size="16MiB",
            global_mem_size="16GiB",
        )
        gpu.sm = [
            SimtSM(
                sm_id=i,
                warp_size=warp_size,
                max_warps_per_sm=64,
                num_lanes=warp_size,
                shared_mem_size="96KiB",
                l1_size="192KiB",
                num_tensor_units=4,
            )
            for i in range(num_sms)
        ]
        return gpu
