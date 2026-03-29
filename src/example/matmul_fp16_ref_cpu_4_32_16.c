/*
 * Normalized CPU form of the reference RK demo's 4x32x16 matmul.
 *
 * Reference demo stores/consumes the right-hand matrix in packed/transposed
 * form for its CPU checker. This example rewrites the computation into the
 * standard row-major shape that the v1 validator accepts:
 *   C[i, j] += A[i, k] * B[k, j]
 */
void reference_cpu_matmul_4_32_16(const _Float16 *A, const _Float16 *B, float *C) {
#pragma npu matmul M=4 N=16 K=32
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 16; j++) {
      float acc = 0;
      for (int k = 0; k < 32; k++)
        acc += A[i * 32 + k] * B[k * 16 + j];
      C[i * 16 + j] = acc;
    }
}
