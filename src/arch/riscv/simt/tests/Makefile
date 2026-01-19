# SIMT Tests Makefile
# Build and run SIMT test programs for gem5 RISC-V

# Toolchain
CROSS_COMPILE ?= riscv64-unknown-elf-
CC = $(CROSS_COMPILE)gcc
AS = $(CROSS_COMPILE)as
LD = $(CROSS_COMPILE)ld
OBJDUMP = $(CROSS_COMPILE)objdump
OBJCOPY = $(CROSS_COMPILE)objcopy

# Flags
CFLAGS = -O2 -march=rv64gc -mabi=lp64d -static -nostdlib
ASFLAGS = -march=rv64gc -mabi=lp64d
LDFLAGS = -static -nostdlib -T linker.ld

# gem5 paths
GEM5_ROOT ?= $(shell cd ../../../.. && pwd)
GEM5_BIN = $(GEM5_ROOT)/build/RISCV/gem5.opt

# Targets
TESTS = gemm_simt simt_test

all: $(TESTS)

# GEMM SIMT test (assembly)
gemm_simt: gemm_simt.S linker.ld
	$(AS) $(ASFLAGS) -o gemm_simt.o gemm_simt.S
	$(LD) $(LDFLAGS) -o gemm_simt gemm_simt.o
	$(OBJDUMP) -d gemm_simt > gemm_simt.dis

# Basic SIMT test (assembly)
simt_test: simt_test.S linker.ld
	$(AS) $(ASFLAGS) -o simt_test.o simt_test.S
	$(LD) $(LDFLAGS) -o simt_test simt_test.o
	$(OBJDUMP) -d simt_test > simt_test.dis

# GEMM C test (if libc available)
gemm_simt_c: gemm_simt.c
	$(CC) $(CFLAGS) -o gemm_simt_c gemm_simt.c

# Linker script
linker.ld:
	@echo "Creating linker script..."
	@echo "OUTPUT_ARCH(riscv)" > linker.ld
	@echo "ENTRY(_start)" >> linker.ld
	@echo "SECTIONS {" >> linker.ld
	@echo "  . = 0x10000;" >> linker.ld
	@echo "  .text : { *(.text) *(.text.*) }" >> linker.ld
	@echo "  .rodata : { *(.rodata) *(.rodata.*) }" >> linker.ld
	@echo "  .data : { *(.data) *(.data.*) }" >> linker.ld
	@echo "  .bss : { *(.bss) *(.bss.*) *(COMMON) }" >> linker.ld
	@echo "}" >> linker.ld

# Run tests on gem5
run-gemm: gemm_simt
	@echo "Running GEMM test on gem5..."
	$(GEM5_BIN) --debug-flags=SIMT \
		$(GEM5_ROOT)/configs/example/se.py \
		--cmd=./gemm_simt

run-simt-test: simt_test
	@echo "Running SIMT basic test on gem5..."
	$(GEM5_BIN) --debug-flags=SIMT \
		$(GEM5_ROOT)/configs/example/se.py \
		--cmd=./simt_test

# Run with full debug output
run-debug: gemm_simt
	$(GEM5_BIN) --debug-flags=SIMT,SIMTWarp,SIMTDivergence \
		$(GEM5_ROOT)/configs/example/se.py \
		--cmd=./gemm_simt 2>&1 | tee debug.log

# Clean
clean:
	rm -f *.o $(TESTS) *.dis *.log linker.ld

# Help
help:
	@echo "SIMT Test Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all          - Build all tests"
	@echo "  gemm_simt    - Build GEMM SIMT test"
	@echo "  simt_test    - Build basic SIMT test"
	@echo "  run-gemm     - Run GEMM test on gem5"
	@echo "  run-simt-test- Run basic SIMT test on gem5"
	@echo "  run-debug    - Run with full debug output"
	@echo "  clean        - Clean build files"
	@echo ""
	@echo "Variables:"
	@echo "  CROSS_COMPILE - Cross compiler prefix (default: riscv64-unknown-elf-)"
	@echo "  GEM5_ROOT     - gem5 root directory"

.PHONY: all clean run-gemm run-simt-test run-debug help
