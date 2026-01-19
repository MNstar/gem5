#!/usr/bin/env python3
# Copyright (c) 2024 gem5 SIMT Extension
# All rights reserved.
#
# GPU SE (Syscall Emulation) mode script
# Similar to se.py but for GPU workloads

import argparse
import sys
import os

import m5
from m5.objects import *
from m5.util import addToPath

# Add gem5 paths
addToPath('../')

from common import Options
from common import Simulation
from common import CacheConfig
from common import MemConfig
from common.Caches import *


def create_gpu(options):
    """Create and configure the SIMT GPU"""
    from m5.objects.SimtGPU import SimtGPU, SimtSM, SimtGPUConfig

    if options.gpu_config == 'small':
        gpu = SimtGPUConfig.create_small_gpu(
            num_sms=options.num_sms,
            warp_size=options.warp_size
        )
    elif options.gpu_config == 'medium':
        gpu = SimtGPUConfig.create_medium_gpu(
            num_sms=options.num_sms,
            warp_size=options.warp_size
        )
    elif options.gpu_config == 'large':
        gpu = SimtGPUConfig.create_large_gpu(
            num_sms=options.num_sms,
            warp_size=options.warp_size
        )
    else:
        # Custom configuration
        gpu = SimtGPU(
            gpu_name=options.gpu_name,
            num_sms=options.num_sms,
            warp_size=options.warp_size,
            max_threads_per_block=options.max_threads_per_block,
            l2_size=options.gpu_l2_size,
        )

        # Create SMs
        gpu.sm = [
            SimtSM(
                sm_id=i,
                warp_size=options.warp_size,
                max_warps_per_sm=options.max_warps_per_sm,
                num_lanes=options.warp_size,
                shared_mem_size=options.shared_mem_size,
                l1_size=options.gpu_l1_size,
            )
            for i in range(options.num_sms)
        ]

    return gpu


def create_system(options):
    """Create the system with CPU and GPU"""

    # Create system
    system = System()
    system.clk_domain = SrcClockDomain()
    system.clk_domain.clock = options.sys_clock
    system.clk_domain.voltage_domain = VoltageDomain()

    system.mem_mode = 'timing'
    system.mem_ranges = [AddrRange(options.mem_size)]

    # Create CPU for host code
    if options.cpu_type == 'atomic':
        CPUClass = AtomicSimpleCPU
    elif options.cpu_type == 'timing':
        CPUClass = TimingSimpleCPU
    elif options.cpu_type == 'minor':
        CPUClass = MinorCPU
    else:
        CPUClass = TimingSimpleCPU

    system.cpu = CPUClass()
    system.cpu.clk_domain = SrcClockDomain()
    system.cpu.clk_domain.clock = options.cpu_clock
    system.cpu.clk_domain.voltage_domain = VoltageDomain()

    # Create GPU
    system.gpu = create_gpu(options)
    system.gpu.clk_domain = SrcClockDomain()
    system.gpu.clk_domain.clock = options.gpu_clock
    system.gpu.clk_domain.voltage_domain = VoltageDomain()

    # Create memory bus
    system.membus = SystemXBar()

    # Connect CPU
    system.cpu.icache_port = system.membus.cpu_side_ports
    system.cpu.dcache_port = system.membus.cpu_side_ports

    # Connect GPU
    system.gpu.dcache_port = system.membus.cpu_side_ports
    system.gpu.icache_port = system.membus.cpu_side_ports

    # Create interrupt controller (for x86/ARM)
    system.cpu.createInterruptController()

    # Connect system port
    system.system_port = system.membus.cpu_side_ports

    # Create memory controller
    system.mem_ctrl = MemCtrl()
    system.mem_ctrl.dram = DDR3_1600_8x8()
    system.mem_ctrl.dram.range = system.mem_ranges[0]
    system.mem_ctrl.port = system.membus.mem_side_ports

    return system


def create_process(options):
    """Create the process to run"""
    process = Process()
    process.executable = options.cmd
    process.cmd = [options.cmd] + options.options.split()

    if options.input:
        process.input = options.input
    if options.output:
        process.output = options.output
    if options.errout:
        process.errout = options.errout

    return process


def get_parser():
    """Create argument parser"""
    parser = argparse.ArgumentParser(description='GPU SE mode simulation')

    # Basic options
    parser.add_argument('--cmd', type=str, required=True,
                        help='Binary to execute')
    parser.add_argument('--options', type=str, default='',
                        help='Command line options for binary')
    parser.add_argument('--input', type=str, default='',
                        help='Input file for process')
    parser.add_argument('--output', type=str, default='',
                        help='Output file for process')
    parser.add_argument('--errout', type=str, default='',
                        help='Error output file for process')

    # System configuration
    parser.add_argument('--sys-clock', type=str, default='1GHz',
                        help='System clock frequency')
    parser.add_argument('--mem-size', type=str, default='2GB',
                        help='System memory size')

    # CPU configuration
    parser.add_argument('--cpu-type', type=str, default='timing',
                        choices=['atomic', 'timing', 'minor'],
                        help='CPU type for host code')
    parser.add_argument('--cpu-clock', type=str, default='2GHz',
                        help='CPU clock frequency')

    # GPU configuration
    parser.add_argument('--gpu-config', type=str, default='custom',
                        choices=['small', 'medium', 'large', 'custom'],
                        help='Predefined GPU configuration')
    parser.add_argument('--gpu-name', type=str, default='SimtGPU',
                        help='GPU name')
    parser.add_argument('--gpu-clock', type=str, default='1GHz',
                        help='GPU clock frequency')
    parser.add_argument('--num-sms', type=int, default=16,
                        help='Number of Streaming Multiprocessors')
    parser.add_argument('--warp-size', type=int, default=32,
                        help='Threads per warp')
    parser.add_argument('--max-warps-per-sm', type=int, default=64,
                        help='Maximum warps per SM')
    parser.add_argument('--max-threads-per-block', type=int, default=1024,
                        help='Maximum threads per block')
    parser.add_argument('--shared-mem-size', type=str, default='48kB',
                        help='Shared memory size per SM')
    parser.add_argument('--gpu-l1-size', type=str, default='128kB',
                        help='L1 cache size per SM')
    parser.add_argument('--gpu-l2-size', type=str, default='4MB',
                        help='L2 cache size')

    return parser


def main():
    parser = get_parser()
    args = parser.parse_args()

    print(f"=== GPU SE Mode Simulation ===")
    print(f"Command: {args.cmd}")
    print(f"GPU: {args.gpu_config} config, {args.num_sms} SMs, warp size {args.warp_size}")

    # Create system
    system = create_system(args)

    # Create process
    process = create_process(args)
    system.cpu.workload = process
    system.cpu.createThreads()

    # Create root
    root = Root(full_system=False, system=system)

    # Instantiate simulation
    m5.instantiate()

    print("Starting simulation...")
    exit_event = m5.simulate()

    print(f"Exiting @ tick {m5.curTick()} because {exit_event.getCause()}")


if __name__ == '__main__':
    main()
