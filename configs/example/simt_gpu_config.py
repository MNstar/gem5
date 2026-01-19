#!/usr/bin/env python3
# Copyright (c) 2024 gem5 SIMT Extension
# All rights reserved.
#
# Simple SIMT GPU configuration examples
# Use these configurations in your simulation scripts

from m5.objects import *


def create_simt_gpu_small():
    """
    Small GPU configuration for testing
    - 4 SMs
    - 32 threads per warp
    - 1GB global memory
    """
    from m5.objects.SimtGPU import SimtGPU, SimtSM

    gpu = SimtGPU(
        gpu_name="SmallSimtGPU",
        num_sms=4,
        warp_size=32,
        max_threads_per_block=512,
        max_blocks_per_grid=65535,
        global_mem_size="1GB",
        l2_size="1MB",
    )

    gpu.sm = [
        SimtSM(
            sm_id=i,
            warp_size=32,
            max_warps_per_sm=32,
            max_threads_per_sm=1024,
            max_blocks_per_sm=16,
            num_lanes=32,
            num_int_units=2,
            num_fp_units=2,
            shared_mem_size="16kB",
            l1_size="32kB",
        )
        for i in range(4)
    ]

    return gpu


def create_simt_gpu_medium():
    """
    Medium GPU configuration
    - 16 SMs
    - 32 threads per warp
    - 4GB global memory
    """
    from m5.objects.SimtGPU import SimtGPU, SimtSM

    gpu = SimtGPU(
        gpu_name="MediumSimtGPU",
        num_sms=16,
        warp_size=32,
        max_threads_per_block=1024,
        max_blocks_per_grid=65535,
        global_mem_size="4GB",
        l2_size="4MB",
    )

    gpu.sm = [
        SimtSM(
            sm_id=i,
            warp_size=32,
            max_warps_per_sm=64,
            max_threads_per_sm=2048,
            max_blocks_per_sm=32,
            num_lanes=32,
            num_int_units=4,
            num_fp_units=4,
            num_sfu_units=1,
            num_ldst_units=1,
            shared_mem_size="48kB",
            l1_size="128kB",
        )
        for i in range(16)
    ]

    return gpu


def create_simt_gpu_large():
    """
    Large GPU configuration with tensor cores
    - 64 SMs
    - 32 threads per warp
    - 16GB global memory
    """
    from m5.objects.SimtGPU import SimtGPU, SimtSM

    gpu = SimtGPU(
        gpu_name="LargeSimtGPU",
        num_sms=64,
        warp_size=32,
        max_threads_per_block=1024,
        max_blocks_per_grid=65535,
        global_mem_size="16GB",
        l2_size="16MB",
        num_l2_banks=16,
    )

    gpu.sm = [
        SimtSM(
            sm_id=i,
            warp_size=32,
            max_warps_per_sm=64,
            max_threads_per_sm=2048,
            max_blocks_per_sm=32,
            num_lanes=32,
            num_int_units=4,
            num_fp_units=4,
            num_sfu_units=2,
            num_ldst_units=2,
            num_tensor_units=4,
            shared_mem_size="96kB",
            l1_size="192kB",
        )
        for i in range(64)
    ]

    return gpu


def create_custom_gpu(
    num_sms=16,
    warp_size=32,
    max_warps_per_sm=64,
    shared_mem_size="48kB",
    l1_size="128kB",
    l2_size="4MB",
    global_mem_size="4GB",
    name="CustomSimtGPU"
):
    """
    Create a custom GPU configuration

    Args:
        num_sms: Number of Streaming Multiprocessors
        warp_size: Threads per warp
        max_warps_per_sm: Maximum warps per SM
        shared_mem_size: Shared memory size per SM
        l1_size: L1 cache size per SM
        l2_size: L2 cache size
        global_mem_size: Global memory size
        name: GPU name

    Returns:
        Configured SimtGPU object
    """
    from m5.objects.SimtGPU import SimtGPU, SimtSM

    gpu = SimtGPU(
        gpu_name=name,
        num_sms=num_sms,
        warp_size=warp_size,
        max_threads_per_block=1024,
        global_mem_size=global_mem_size,
        l2_size=l2_size,
    )

    gpu.sm = [
        SimtSM(
            sm_id=i,
            warp_size=warp_size,
            max_warps_per_sm=max_warps_per_sm,
            num_lanes=warp_size,
            shared_mem_size=shared_mem_size,
            l1_size=l1_size,
        )
        for i in range(num_sms)
    ]

    return gpu


# Example usage in a simulation script:
#
# from simt_gpu_config import create_simt_gpu_medium
#
# system = System()
# system.gpu = create_simt_gpu_medium()
# system.gpu.clk_domain = SrcClockDomain(clock='1GHz')
#
# # Connect GPU to memory bus
# system.gpu.dcache_port = system.membus.cpu_side_ports
# system.gpu.icache_port = system.membus.cpu_side_ports
