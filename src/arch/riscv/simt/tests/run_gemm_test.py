#!/usr/bin/env python3
"""
gem5 SIMT GEMM Test Runner

This script runs the SIMT GEMM test on gem5 RISC-V simulator.
"""

import argparse
import os
import sys

# Add gem5 paths
gem5_root = os.path.dirname(os.path.abspath(__file__))
for _ in range(5):  # Navigate up to gem5 root
    gem5_root = os.path.dirname(gem5_root)

sys.path.insert(0, os.path.join(gem5_root, 'configs'))

import m5
from m5.objects import *
from m5.util import addToPath

addToPath(os.path.join(gem5_root, 'configs'))

from common import SimpleOpts
from common.Caches import *


def create_system(args):
    """Create the gem5 system for SIMT testing."""

    # Create the system
    system = System()

    # Set up clock domain
    system.clk_domain = SrcClockDomain()
    system.clk_domain.clock = '1GHz'
    system.clk_domain.voltage_domain = VoltageDomain()

    # Set up memory mode and range
    system.mem_mode = 'timing'
    system.mem_ranges = [AddrRange('512MB')]

    # Create CPU
    system.cpu = RiscvTimingSimpleCPU()

    # Create memory bus
    system.membus = SystemXBar()

    # Connect CPU to memory bus
    system.cpu.icache_port = system.membus.cpu_side_ports
    system.cpu.dcache_port = system.membus.cpu_side_ports

    # Create interrupt controller
    system.cpu.createInterruptController()

    # Connect system port
    system.system_port = system.membus.cpu_side_ports

    # Create memory controller
    system.mem_ctrl = MemCtrl()
    system.mem_ctrl.dram = DDR3_1600_8x8()
    system.mem_ctrl.dram.range = system.mem_ranges[0]
    system.mem_ctrl.port = system.membus.mem_side_ports

    return system


def run_gemm_test(args):
    """Run the GEMM test."""

    # Create the system
    system = create_system(args)

    # Set up the workload
    binary = args.binary
    if not os.path.exists(binary):
        print(f"Error: Binary not found: {binary}")
        sys.exit(1)

    system.workload = SEWorkload.init_compatible(binary)

    # Create process
    process = Process()
    process.cmd = [binary]
    system.cpu.workload = process
    system.cpu.createThreads()

    # Instantiate the system
    root = Root(full_system=False, system=system)
    m5.instantiate()

    print(f"Running GEMM test: {binary}")
    print("=" * 60)

    # Run simulation
    exit_event = m5.simulate()

    print("=" * 60)
    print(f"Simulation finished: {exit_event.getCause()}")
    print(f"Simulated ticks: {m5.curTick()}")

    # Check exit code
    if exit_event.getCause() == "exiting with last active thread context":
        exit_code = system.cpu.workload[0].exitCode
        if exit_code == 0:
            print("GEMM Test PASSED!")
        else:
            print(f"GEMM Test FAILED with {exit_code} errors")
        return exit_code

    return 1


def main():
    parser = argparse.ArgumentParser(description='Run SIMT GEMM Test')
    parser.add_argument('--binary', type=str,
                        default='gemm_simt',
                        help='Path to GEMM test binary')
    parser.add_argument('--debug-flags', type=str,
                        default='',
                        help='gem5 debug flags (e.g., SIMT,SIMTWarp)')

    args = parser.parse_args()

    # Set debug flags if specified
    if args.debug_flags:
        for flag in args.debug_flags.split(','):
            m5.debug.flags[flag].enable()

    return run_gemm_test(args)


if __name__ == '__main__':
    sys.exit(main())
