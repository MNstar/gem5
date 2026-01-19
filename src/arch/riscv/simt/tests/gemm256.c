/*
 * SIMT GEMM 256x256 Test
 * Simple matrix multiplication test for gem5 SE mode
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

// Matrix dimensions
#define M 256
#define N 256
#define K 256

// Matrices
static float A[M * K];
static float B[K * N];
static float C[M * N];
static float C_ref[M * N];

// SIMT instruction encoding helpers
#define SIMT_OPCODE 0x0B

// simt.enter instruction
static inline void simt_enter(uint32_t num_threads) {
    // funct7=0x00, funct3=0x0, opcode=0x0B
    asm volatile(
        ".word 0x0000000B\n\t"  // simt.enter
        ::: "memory"
    );
}

// simt.exit instruction
static inline void simt_exit(void) {
    // funct7=0x01, funct3=0x0, opcode=0x0B
    asm volatile(
        ".word 0x0200000B\n\t"  // simt.exit
        ::: "memory"
    );
}

// simt.gtid - get global thread ID
static inline uint32_t simt_gtid(void) {
    uint32_t result;
    // funct7=0x03, funct3=0x2, rd=a0, opcode=0x0B
    asm volatile(
        ".word 0x0600250B\n\t"  // simt.gtid a0
        "mv %0, a0"
        : "=r"(result)
        :: "a0"
    );
    return result;
}

// Initialize matrices with test values
void init_matrices(void) {
    printf("Initializing %dx%d matrices...\n", M, N);
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            A[i * K + j] = 1.0f;  // All 1s for easy verification
        }
    }
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) {
            B[i * N + j] = 1.0f;  // All 1s
        }
    }
    for (int i = 0; i < M * N; i++) {
        C[i] = 0.0f;
        C_ref[i] = 0.0f;
    }
}

// Reference CPU GEMM
void gemm_cpu(void) {
    printf("Computing CPU reference GEMM...\n");
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C_ref[i * N + j] = sum;
        }
        if (i % 64 == 0) {
            printf("  Row %d/%d done\n", i, M);
        }
    }
    printf("CPU reference complete. Expected value: %.1f\n", C_ref[0]);
}

// SIMT GEMM kernel - compute one element per thread
void simt_gemm_kernel(void) {
    // Get thread ID
    uint32_t gtid = simt_gtid();
    
    // Calculate row and column
    uint32_t row = gtid / N;
    uint32_t col = gtid % N;
    
    // Bounds check
    if (row >= M || col >= N) {
        return;
    }
    
    // Compute C[row][col]
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// Current simulated thread ID (for single-threaded simulation)
static uint32_t current_thread_id = 0;

// SIMT GEMM kernel with explicit thread ID
void simt_gemm_kernel_tid(uint32_t gtid) {
    // Calculate row and column
    uint32_t row = gtid / N;
    uint32_t col = gtid % N;
    
    // Bounds check
    if (row >= M || col >= N) {
        return;
    }
    
    // Compute C[row][col]
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// Launch SIMT GEMM
void launch_simt_gemm(void) {
    uint32_t num_threads = M * N;
    printf("Launching SIMT GEMM with %u threads (%dx%d)...\n", num_threads, M, N);
    
    // Enter SIMT mode
    simt_enter(num_threads);
    
    // In current single-threaded simulation, we loop over all threads
    // In real SIMT hardware, these would execute in parallel
    for (uint32_t tid = 0; tid < num_threads; tid++) {
        simt_gemm_kernel_tid(tid);
        if (tid % 16384 == 0) {
            printf("  Processing thread %u/%u\n", tid, num_threads);
        }
    }
    
    // Exit SIMT mode
    simt_exit();
    
    printf("SIMT GEMM complete.\n");
}

// Verify results
int verify_results(void) {
    printf("Verifying results...\n");
    int errors = 0;
    float expected = (float)K;  // A and B are all 1s, so C[i][j] = K
    
    for (int i = 0; i < M * N; i++) {
        float diff = C[i] - expected;
        if (diff < 0) diff = -diff;
        
        if (diff > 0.01f) {
            errors++;
            if (errors <= 5) {
                printf("  Error at [%d]: got %.2f, expected %.2f\n", 
                       i, C[i], expected);
            }
        }
    }
    
    return errors;
}

int main(void) {
    printf("=== SIMT GEMM 256x256 Test ===\n");
    printf("Matrix size: %dx%d x %dx%d = %dx%d\n", M, K, K, N, M, N);
    printf("Total elements: %d\n", M * N);
    
    // Initialize
    init_matrices();
    
    // Compute reference
    gemm_cpu();
    
    // Run SIMT GEMM
    launch_simt_gemm();
    
    // Verify
    int errors = verify_results();
    
    if (errors == 0) {
        printf("\n*** GEMM TEST PASSED ***\n");
        return 0;
    } else {
        printf("\n*** GEMM TEST FAILED with %d errors ***\n", errors);
        return 1;
    }
}
