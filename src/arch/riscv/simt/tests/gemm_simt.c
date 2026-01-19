/*
 * SIMT GEMM (General Matrix Multiply) Test
 * C = A * B where A is MxK, B is KxN, C is MxN
 *
 * This test demonstrates SIMT execution with:
 * - Parallel thread execution across matrix elements
 * - Shared memory for tile-based multiplication
 * - Barrier synchronization
 * - Thread ID queries
 */

#include <stdint.h>

// SIMT instruction macros (custom-0 opcode = 0x0B)
// Format: funct7[31:25] | rs2[24:20] | rs1[19:15] | funct3[14:12] | rd[11:7] | opcode[6:0]

// Mode control (funct3=0x0)
#define SIMT_ENTER(rd, rs1, rs2) \
    asm volatile(".word %0" :: "i"((0x00 << 25) | ((rs2) << 20) | ((rs1) << 15) | (0x0 << 12) | ((rd) << 7) | 0x0B))

#define SIMT_EXIT() \
    asm volatile(".word %0" :: "i"((0x01 << 25) | (0x0 << 12) | 0x0B))

#define SIMT_BARRIER(imm) \
    asm volatile(".word %0" :: "i"((0x02 << 25) | (0x0 << 12) | ((imm) << 7) | 0x0B))

// Thread ID queries (funct3=0x2)
static inline uint32_t simt_laneid() {
    uint32_t result;
    asm volatile(
        ".word %1\n\t"
        "mv %0, a0"
        : "=r"(result)
        : "i"((0x00 << 25) | (0x2 << 12) | (10 << 7) | 0x0B)  // rd=a0
        : "a0"
    );
    return result;
}

static inline uint32_t simt_warpid() {
    uint32_t result;
    asm volatile(
        ".word %1\n\t"
        "mv %0, a0"
        : "=r"(result)
        : "i"((0x01 << 25) | (0x2 << 12) | (10 << 7) | 0x0B)
        : "a0"
    );
    return result;
}

static inline uint32_t simt_gtid() {
    uint32_t result;
    asm volatile(
        ".word %1\n\t"
        "mv %0, a0"
        : "=r"(result)
        : "i"((0x03 << 25) | (0x2 << 12) | (10 << 7) | 0x0B)
        : "a0"
    );
    return result;
}

// Block/Grid config (funct3=0x4)
static inline uint32_t simt_blockid() {
    uint32_t result;
    asm volatile(
        ".word %1\n\t"
        "mv %0, a0"
        : "=r"(result)
        : "i"((0x00 << 25) | (0x4 << 12) | (10 << 7) | 0x0B)
        : "a0"
    );
    return result;
}

static inline uint32_t simt_blockdim() {
    uint32_t result;
    asm volatile(
        ".word %1\n\t"
        "mv %0, a0"
        : "=r"(result)
        : "i"((0x01 << 25) | (0x4 << 12) | (10 << 7) | 0x0B)
        : "a0"
    );
    return result;
}

// Matrix dimensions
#define M 256
#define N 256
#define K 256
#define TILE_SIZE 16
#define WARP_SIZE 32

// Matrices (for testing, would be in global memory)
float A[M * K];
float B[K * N];
float C[M * N];
float C_ref[M * N];  // Reference result

// Shared memory simulation (in real SIMT, this would be hardware shared memory)
float shared_A[TILE_SIZE * TILE_SIZE];
float shared_B[TILE_SIZE * TILE_SIZE];

// Initialize matrices with test values
void init_matrices() {
    for (int i = 0; i < M * K; i++) {
        A[i] = (float)(i % 10) * 0.1f;
    }
    for (int i = 0; i < K * N; i++) {
        B[i] = (float)(i % 10) * 0.1f;
    }
    for (int i = 0; i < M * N; i++) {
        C[i] = 0.0f;
        C_ref[i] = 0.0f;
    }
}

// Reference CPU GEMM for verification
void gemm_cpu() {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C_ref[i * N + j] = sum;
        }
    }
}

// SIMT GEMM kernel (executed by each thread)
// Each thread computes one element of C
void gemm_simt_kernel() {
    // Get thread indices
    uint32_t gtid = simt_gtid();
    uint32_t block_id = simt_blockid();
    uint32_t lane_id = simt_laneid();

    // Calculate row and column this thread handles
    uint32_t threads_per_row = N;
    uint32_t row = gtid / threads_per_row;
    uint32_t col = gtid % threads_per_row;

    // Bounds check
    if (row >= M || col >= N) {
        return;
    }

    // Compute C[row][col] = sum(A[row][k] * B[k][col]) for k=0..K-1
    float sum = 0.0f;

    // Tiled computation with shared memory
    for (int tile = 0; tile < K; tile += TILE_SIZE) {
        // Load tile of A into shared memory (collaborative loading)
        int local_row = lane_id / TILE_SIZE;
        int local_col = lane_id % TILE_SIZE;

        if (local_row < TILE_SIZE && (row < M) && (tile + local_col < K)) {
            shared_A[local_row * TILE_SIZE + local_col] =
                A[row * K + tile + local_col];
        }

        // Load tile of B into shared memory
        if (local_row < TILE_SIZE && (tile + local_row < K) && (col < N)) {
            shared_B[local_row * TILE_SIZE + local_col] =
                B[(tile + local_row) * N + col];
        }

        // Synchronize threads within warp
        SIMT_BARRIER(0);

        // Compute partial sum using shared memory
        for (int k = 0; k < TILE_SIZE && (tile + k) < K; k++) {
            sum += shared_A[local_row * TILE_SIZE + k] *
                   shared_B[k * TILE_SIZE + local_col];
        }

        // Synchronize before loading next tile
        SIMT_BARRIER(0);
    }

    // Write result
    C[row * N + col] = sum;
}

// Simple GEMM kernel (no tiling, for basic testing)
void gemm_simt_simple_kernel() {
    uint32_t gtid = simt_gtid();

    uint32_t row = gtid / N;
    uint32_t col = gtid % N;

    if (row >= M || col >= N) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// Verify results
int verify_results() {
    const float epsilon = 1e-4f;
    int errors = 0;

    for (int i = 0; i < M * N; i++) {
        float diff = C[i] - C_ref[i];
        if (diff < 0) diff = -diff;

        if (diff > epsilon) {
            errors++;
            if (errors <= 10) {
                // Print first 10 errors (would use printf in real code)
            }
        }
    }

    return errors;
}

// SIMT launch wrapper - enters SIMT mode and executes kernel
void launch_simt_gemm(uint32_t num_threads) {
    // Enter SIMT mode with num_threads threads
    // simt.enter: funct7=0x00, funct3=0x0, opcode=0x0B
    asm volatile(
        ".word %0\n\t"
        :: "i"((0x00 << 25) | (0 << 20) | (0 << 15) | (0x0 << 12) | (0 << 7) | 0x0B)
    );

    // In SIMT mode, each thread executes this code with different thread ID
    uint32_t gtid = simt_gtid();
    uint32_t row = gtid / N;
    uint32_t col = gtid % N;

    // Bounds check
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }

    // Exit SIMT mode
    // simt.exit: funct7=0x01, funct3=0x0, opcode=0x0B
    asm volatile(
        ".word %0\n\t"
        :: "i"((0x01 << 25) | (0x0 << 12) | 0x0B)
    );
}

// Simple write to show progress (writes to memory-mapped I/O address)
static inline void print_char(char c) {
    volatile char *uart = (volatile char *)0x10000000;
    *uart = c;
}

static inline void print_str(const char *s) {
    while (*s) print_char(*s++);
}

static inline void print_hex(uint32_t val) {
    const char hex[] = "0123456789ABCDEF";
    for (int i = 28; i >= 0; i -= 4) {
        print_char(hex[(val >> i) & 0xF]);
    }
}

// Main test function
int main() {
    print_str("SIMT GEMM 256x256 Test\n");

    // Initialize test data
    print_str("Initializing matrices...\n");
    init_matrices();

    // Compute reference result on CPU
    print_str("Computing CPU reference...\n");
    gemm_cpu();

    // Number of threads = M * N (one thread per output element)
    uint32_t num_threads = M * N;
    print_str("Launching SIMT GEMM with ");
    print_hex(num_threads);
    print_str(" threads...\n");

    // Launch SIMT GEMM
    launch_simt_gemm(num_threads);

    // Verify results
    print_str("Verifying results...\n");
    int errors = verify_results();

    if (errors == 0) {
        print_str("GEMM test PASSED!\n");
        return 0;
    } else {
        print_str("GEMM test FAILED with ");
        print_hex(errors);
        print_str(" errors\n");
        return 1;
    }
}
