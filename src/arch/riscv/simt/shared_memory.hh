/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT Shared Memory with Atomic Operations
 */

#ifndef __ARCH_RISCV_SIMT_SHARED_MEMORY_HH__
#define __ARCH_RISCV_SIMT_SHARED_MEMORY_HH__

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

#include "base/types.hh"

namespace gem5
{

namespace RiscvISA
{

/**
 * Atomic Operation Types
 */
enum class AtomicOp
{
    ADD,
    SUB,
    MIN,
    MAX,
    UMIN,
    UMAX,
    AND,
    OR,
    XOR,
    SWAP,
    CAS,      // Compare-and-swap
    LOAD,     // Atomic load
    STORE     // Atomic store
};

/**
 * Shared Memory Bank
 *
 * Represents a single memory bank with support for atomic operations.
 * Banks allow parallel access to different addresses to avoid conflicts.
 */
class SharedMemoryBank
{
  private:
    std::vector<uint8_t> data;
    std::mutex bankMutex;
    uint32_t bankId;
    uint64_t accessCount;
    uint64_t conflictCount;

  public:
    SharedMemoryBank(uint32_t id, size_t size)
        : data(size, 0), bankId(id), accessCount(0), conflictCount(0) {}

    // Basic read/write
    uint8_t read(Addr offset) const {
        if (offset >= data.size()) return 0;
        return data[offset];
    }

    void write(Addr offset, uint8_t val) {
        if (offset >= data.size()) return;
        data[offset] = val;
    }

    // Templated read/write for different sizes
    template<typename T>
    T readTyped(Addr offset) const {
        if (offset + sizeof(T) > data.size()) return 0;
        T val = 0;
        for (size_t i = 0; i < sizeof(T); i++) {
            val |= static_cast<T>(data[offset + i]) << (i * 8);
        }
        return val;
    }

    template<typename T>
    void writeTyped(Addr offset, T val) {
        if (offset + sizeof(T) > data.size()) return;
        for (size_t i = 0; i < sizeof(T); i++) {
            data[offset + i] = static_cast<uint8_t>(val >> (i * 8));
        }
    }

    // Atomic operations
    template<typename T>
    T atomicOp(Addr offset, T operand, AtomicOp op) {
        std::lock_guard<std::mutex> lock(bankMutex);
        accessCount++;

        T oldVal = readTyped<T>(offset);
        T newVal = oldVal;

        switch (op) {
            case AtomicOp::ADD:
                newVal = oldVal + operand;
                break;
            case AtomicOp::SUB:
                newVal = oldVal - operand;
                break;
            case AtomicOp::MIN:
                newVal = std::min(static_cast<typename std::make_signed<T>::type>(oldVal),
                                  static_cast<typename std::make_signed<T>::type>(operand));
                break;
            case AtomicOp::MAX:
                newVal = std::max(static_cast<typename std::make_signed<T>::type>(oldVal),
                                  static_cast<typename std::make_signed<T>::type>(operand));
                break;
            case AtomicOp::UMIN:
                newVal = std::min(oldVal, operand);
                break;
            case AtomicOp::UMAX:
                newVal = std::max(oldVal, operand);
                break;
            case AtomicOp::AND:
                newVal = oldVal & operand;
                break;
            case AtomicOp::OR:
                newVal = oldVal | operand;
                break;
            case AtomicOp::XOR:
                newVal = oldVal ^ operand;
                break;
            case AtomicOp::SWAP:
                newVal = operand;
                break;
            case AtomicOp::LOAD:
                // Just return old value, no update
                return oldVal;
            case AtomicOp::STORE:
                newVal = operand;
                break;
            default:
                break;
        }

        writeTyped<T>(offset, newVal);
        return oldVal;
    }

    // Compare-and-swap
    template<typename T>
    bool compareAndSwap(Addr offset, T expected, T desired, T& oldVal) {
        std::lock_guard<std::mutex> lock(bankMutex);
        accessCount++;

        oldVal = readTyped<T>(offset);
        if (oldVal == expected) {
            writeTyped<T>(offset, desired);
            return true;
        }
        return false;
    }

    // Statistics
    uint64_t getAccessCount() const { return accessCount; }
    uint64_t getConflictCount() const { return conflictCount; }
    void incrementConflict() { conflictCount++; }
    void resetStats() { accessCount = 0; conflictCount = 0; }

    // Size
    size_t size() const { return data.size(); }
    void resize(size_t newSize) { data.resize(newSize, 0); }
    void clear() { std::fill(data.begin(), data.end(), 0); }
};

/**
 * Banked Shared Memory
 *
 * Implements shared memory with multiple banks to allow parallel access.
 * Addresses are interleaved across banks to reduce conflicts.
 */
class BankedSharedMemory
{
  public:
    static const uint32_t DEFAULT_NUM_BANKS = 32;
    static const uint32_t DEFAULT_BANK_SIZE = 1024;  // 1KB per bank
    static const uint32_t BANK_INTERLEAVE = 4;       // 4-byte interleave

  private:
    std::vector<SharedMemoryBank> banks;
    uint32_t numBanks;
    uint32_t bankSize;
    uint32_t totalSize;
    Addr baseAddr;

    // Statistics
    uint64_t totalAccesses;
    uint64_t bankConflicts;

  public:
    BankedSharedMemory(uint32_t nBanks = DEFAULT_NUM_BANKS,
                       uint32_t bSize = DEFAULT_BANK_SIZE,
                       Addr base = 0x10000000)
        : numBanks(nBanks), bankSize(bSize),
          totalSize(nBanks * bSize), baseAddr(base),
          totalAccesses(0), bankConflicts(0)
    {
        for (uint32_t i = 0; i < numBanks; i++) {
            banks.emplace_back(i, bankSize);
        }
    }

    // Address to bank mapping
    uint32_t getBank(Addr addr) const {
        return (addr / BANK_INTERLEAVE) % numBanks;
    }

    Addr getBankOffset(Addr addr) const {
        uint32_t bankIdx = (addr / BANK_INTERLEAVE) % numBanks;
        uint32_t wordIdx = addr / (numBanks * BANK_INTERLEAVE);
        uint32_t byteInWord = addr % BANK_INTERLEAVE;
        return wordIdx * BANK_INTERLEAVE + byteInWord;
    }

    // Check for bank conflicts
    bool hasBankConflict(const std::vector<Addr>& addrs) const {
        std::vector<bool> bankUsed(numBanks, false);
        for (Addr addr : addrs) {
            uint32_t bank = getBank(addr);
            if (bankUsed[bank]) {
                return true;
            }
            bankUsed[bank] = true;
        }
        return false;
    }

    // Count bank conflicts
    uint32_t countBankConflicts(const std::vector<Addr>& addrs) const {
        std::vector<uint32_t> bankAccessCount(numBanks, 0);
        for (Addr addr : addrs) {
            bankAccessCount[getBank(addr)]++;
        }

        uint32_t conflicts = 0;
        for (uint32_t count : bankAccessCount) {
            if (count > 1) {
                conflicts += count - 1;
            }
        }
        return conflicts;
    }

    // Basic read/write
    uint8_t read(Addr addr) {
        if (addr >= totalSize) return 0;
        totalAccesses++;
        return banks[getBank(addr)].read(getBankOffset(addr));
    }

    void write(Addr addr, uint8_t val) {
        if (addr >= totalSize) return;
        totalAccesses++;
        banks[getBank(addr)].write(getBankOffset(addr), val);
    }

    // Templated read/write
    template<typename T>
    T readTyped(Addr addr) {
        if (addr + sizeof(T) > totalSize) return 0;
        totalAccesses++;

        // For simplicity, assume aligned access within a bank
        return banks[getBank(addr)].readTyped<T>(getBankOffset(addr));
    }

    template<typename T>
    void writeTyped(Addr addr, T val) {
        if (addr + sizeof(T) > totalSize) return;
        totalAccesses++;

        banks[getBank(addr)].writeTyped<T>(getBankOffset(addr), val);
    }

    // Atomic operations
    template<typename T>
    T atomicOp(Addr addr, T operand, AtomicOp op) {
        if (addr + sizeof(T) > totalSize) return 0;
        totalAccesses++;

        return banks[getBank(addr)].atomicOp<T>(getBankOffset(addr),
                                                 operand, op);
    }

    // Compare-and-swap
    template<typename T>
    bool compareAndSwap(Addr addr, T expected, T desired, T& oldVal) {
        if (addr + sizeof(T) > totalSize) return false;
        totalAccesses++;

        return banks[getBank(addr)].compareAndSwap<T>(getBankOffset(addr),
                                                       expected, desired,
                                                       oldVal);
    }

    // Parallel access with conflict tracking
    template<typename T>
    std::vector<T> parallelRead(const std::vector<Addr>& addrs,
                                const std::vector<bool>& mask) {
        std::vector<T> results(addrs.size(), 0);

        uint32_t conflicts = countBankConflicts(addrs);
        bankConflicts += conflicts;

        for (size_t i = 0; i < addrs.size(); i++) {
            if (mask[i]) {
                results[i] = readTyped<T>(addrs[i]);
            }
        }

        return results;
    }

    template<typename T>
    void parallelWrite(const std::vector<Addr>& addrs,
                       const std::vector<T>& values,
                       const std::vector<bool>& mask) {
        uint32_t conflicts = countBankConflicts(addrs);
        bankConflicts += conflicts;

        for (size_t i = 0; i < addrs.size(); i++) {
            if (mask[i]) {
                writeTyped<T>(addrs[i], values[i]);
            }
        }
    }

    // Configuration
    Addr getBaseAddr() const { return baseAddr; }
    void setBaseAddr(Addr addr) { baseAddr = addr; }
    uint32_t getTotalSize() const { return totalSize; }
    uint32_t getNumBanks() const { return numBanks; }
    uint32_t getBankSize() const { return bankSize; }

    // Statistics
    uint64_t getTotalAccesses() const { return totalAccesses; }
    uint64_t getBankConflicts() const { return bankConflicts; }
    double getConflictRate() const {
        if (totalAccesses == 0) return 0.0;
        return static_cast<double>(bankConflicts) / totalAccesses;
    }

    void resetStats() {
        totalAccesses = 0;
        bankConflicts = 0;
        for (auto& bank : banks) {
            bank.resetStats();
        }
    }

    // Clear memory
    void clear() {
        for (auto& bank : banks) {
            bank.clear();
        }
    }

    // Resize
    void resize(uint32_t newTotalSize) {
        uint32_t newBankSize = newTotalSize / numBanks;
        for (auto& bank : banks) {
            bank.resize(newBankSize);
        }
        bankSize = newBankSize;
        totalSize = newTotalSize;
    }
};

/**
 * Atomic Reduction Operations
 *
 * Helper class for performing warp-wide reductions using shared memory.
 */
class AtomicReduction
{
  public:
    enum class ReductionOp
    {
        SUM,
        PRODUCT,
        MIN,
        MAX,
        AND,
        OR,
        XOR
    };

    template<typename T>
    static T reduce(BankedSharedMemory& smem,
                    const std::vector<T>& values,
                    const std::vector<bool>& mask,
                    ReductionOp op,
                    Addr scratchAddr) {
        // Use shared memory for tree reduction
        uint32_t activeCount = 0;
        for (bool m : mask) {
            if (m) activeCount++;
        }

        if (activeCount == 0) return 0;

        // Write initial values
        for (size_t i = 0; i < values.size(); i++) {
            if (mask[i]) {
                smem.writeTyped<T>(scratchAddr + i * sizeof(T), values[i]);
            }
        }

        // Tree reduction
        for (uint32_t stride = 1; stride < values.size(); stride *= 2) {
            for (size_t i = 0; i < values.size(); i += stride * 2) {
                if (i + stride < values.size() && mask[i] && mask[i + stride]) {
                    T val1 = smem.readTyped<T>(scratchAddr + i * sizeof(T));
                    T val2 = smem.readTyped<T>(scratchAddr + (i + stride) * sizeof(T));
                    T result = applyOp(val1, val2, op);
                    smem.writeTyped<T>(scratchAddr + i * sizeof(T), result);
                }
            }
        }

        return smem.readTyped<T>(scratchAddr);
    }

  private:
    template<typename T>
    static T applyOp(T a, T b, ReductionOp op) {
        switch (op) {
            case ReductionOp::SUM: return a + b;
            case ReductionOp::PRODUCT: return a * b;
            case ReductionOp::MIN: return std::min(a, b);
            case ReductionOp::MAX: return std::max(a, b);
            case ReductionOp::AND: return a & b;
            case ReductionOp::OR: return a | b;
            case ReductionOp::XOR: return a ^ b;
            default: return a;
        }
    }
};

} // namespace RiscvISA
} // namespace gem5

#endif // __ARCH_RISCV_SIMT_SHARED_MEMORY_HH__
