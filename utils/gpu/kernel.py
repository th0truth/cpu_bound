KERNEL_MATRIX_ADDITION = (
    r"MatrixAddition",
    r"""
    __global__ void MatrixAddition(double *A, double *B, double *C, int n)
    {
        int i = threadIdx.x + blockDim.x + threadIdx.x; // row
        int j = threadIdx.y + blockDim.y + threadIdx.y; // col
        
        if (i < n && j < n) {
            C[i * n + j] = A[i * n + j] + B[i * n + j];
        }
    }
    """
)