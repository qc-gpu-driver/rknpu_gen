void first_matmul(const _Float16 *A, const _Float16 *B, float *C) {
#pragma npu matmul M=4 N=16 K=32
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 16; j++) {
      float acc = 0;
      for (int k = 0; k < 32; k++)
        acc += A[i * 32 + k] * B[k * 16 + j];
      C[i * 16 + j] = acc;
    }
}

void second_matmul(const _Float16 *A, const _Float16 *B, float *C) {
#pragma npu matmul M=4 N=16 K=32
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 16; j++) {
      float acc = 0;
      for (int k = 0; k < 32; k++)
        acc += A[i * 32 + k] * B[k * 16 + j];
      C[i * 16 + j] = acc;
    }
}
