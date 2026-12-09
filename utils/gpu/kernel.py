KERNEL_MATRIX_ADDITION = (
    r"MatrixAddition",
    r"""
    __global__ void MatrixAddition(const double *A, const double *B, double *C, int rows, int cols)
    {
        int i = threadIdx.x + blockDim.x + threadIdx.x; // row
        int j = threadIdx.y + blockDim.y + threadIdx.y; // col
        
        if (i < rows && j < cols) {
            int idx = i * cols * j;
            C[idx] = A[idx] + B[idx];
        }
    }
    """
)