/*
 * Copyright (c) 2024 gem5 SIMT Extension
 * All rights reserved.
 *
 * SIMT GPU - Main GPU class similar to O3CPU
 */

#ifndef __GPU_SIMT_GPU_HH__
#define __GPU_SIMT_GPU_HH__

#include <vector>
#include <queue>
#include <memory>

#include "base/statistics.hh"
#include "mem/port.hh"
#include "params/SimtGPU.hh"
#include "sim/clocked_object.hh"
#include "sim/system.hh"

namespace gem5 {
namespace simt {

class StreamingMultiprocessor;
class GPUExecContext;

/**
 * Kernel launch descriptor
 */
struct KernelDescriptor
{
    uint64_t kernelId;
    Addr kernelPC;
    uint32_t gridDimX, gridDimY, gridDimZ;
    uint32_t blockDimX, blockDimY, blockDimZ;
    uint32_t sharedMemSize;
    Addr argPtr;
    uint32_t argSize;

    uint32_t totalBlocks() const {
        return gridDimX * gridDimY * gridDimZ;
    }

    uint32_t threadsPerBlock() const {
        return blockDimX * blockDimY * blockDimZ;
    }
};

/**
 * Thread block descriptor
 */
struct ThreadBlock
{
    uint32_t blockIdX, blockIdY, blockIdZ;
    uint32_t blockIdx;  // Linear block index
    const KernelDescriptor* kernel;
    StreamingMultiprocessor* assignedSM;
    bool completed;
};

/**
 * GPU Memory Port
 */
class GPUPort : public RequestPort
{
  private:
    GPU* gpu;
    std::string portName;

  public:
    GPUPort(const std::string& name, GPU* _gpu)
        : RequestPort(name), gpu(_gpu), portName(name) {}

    bool recvTimingResp(PacketPtr pkt) override;
    void recvReqRetry() override;
};

/**
 * SIMT GPU - Main GPU SimObject
 *
 * This is the top-level GPU object that manages:
 * - Streaming Multiprocessors (SMs)
 * - Kernel launches and scheduling
 * - Global memory access
 * - L2 cache
 */
class GPU : public ClockedObject
{
  public:
    using Params = SimtGPUParams;

    GPU(const Params& p);
    ~GPU();

    void init() override;
    void startup() override;

    /** Get ports for memory access */
    Port& getPort(const std::string& if_name,
                  PortID idx = InvalidPortID) override;

    /** Kernel management */
    uint64_t launchKernel(const KernelDescriptor& kernel);
    bool isKernelComplete(uint64_t kernelId) const;
    void waitKernelComplete(uint64_t kernelId);

    /** Block scheduling */
    void scheduleBlock(ThreadBlock* block);
    void blockCompleted(ThreadBlock* block);

    /** Memory access from SMs */
    bool sendMemRequest(PacketPtr pkt, int smId);
    void handleMemResponse(PacketPtr pkt);

    /** Statistics */
    void regStats() override;

    /** Getters */
    uint32_t getWarpSize() const { return warpSize; }
    uint32_t getNumSMs() const { return numSMs; }
    System* getSystem() const { return system; }
    GPUExecContext* getExecContext() { return execContext.get(); }

  protected:
    /** Configuration */
    const uint32_t gpuId;
    const std::string gpuName;
    const uint32_t numSMs;
    const uint32_t warpSize;
    const uint32_t maxThreadsPerBlock;
    const uint32_t maxBlocksPerGrid;

    /** System pointer */
    System* system;

    /** Streaming Multiprocessors */
    std::vector<StreamingMultiprocessor*> sms;

    /** GPU Execution Context */
    std::unique_ptr<GPUExecContext> execContext;

    /** Memory ports */
    GPUPort dcachePort;
    GPUPort icachePort;

    /** Kernel management */
    uint64_t nextKernelId;
    std::queue<KernelDescriptor> pendingKernels;
    std::vector<KernelDescriptor> activeKernels;

    /** Block scheduling */
    std::queue<ThreadBlock*> pendingBlocks;
    std::vector<ThreadBlock*> activeBlocks;

    /** Events */
    EventFunctionWrapper tickEvent;
    void tick();

    /** Block scheduler */
    void scheduleBlocks();
    StreamingMultiprocessor* findAvailableSM();

    /** Statistics */
    struct GPUStats : public statistics::Group
    {
        GPUStats(GPU* gpu);

        statistics::Scalar kernelsLaunched;
        statistics::Scalar kernelsCompleted;
        statistics::Scalar blocksScheduled;
        statistics::Scalar blocksCompleted;
        statistics::Scalar totalCycles;
        statistics::Scalar busyCycles;
        statistics::Scalar idleCycles;

        statistics::Vector smUtilization;
        statistics::Histogram blockExecutionTime;
        statistics::Histogram kernelExecutionTime;
    } stats;
};

} // namespace simt
} // namespace gem5

#endif // __GPU_SIMT_GPU_HH__
