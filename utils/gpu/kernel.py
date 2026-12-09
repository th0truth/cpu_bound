from dataclasses import dataclass


@dataclass
class KernelSpec:
    name: str
    code: str


KERNEL_MATRIX_ADDITION = KernelSpec(
    "MatrixAddition", 
    r"""
    __global__ void MatrixAddition(const double *A, const double *B, double *C, int rows, int cols)
    {
        int rowId = threadIdx.y + blockIdx.y * blockDim.y;
        int colId = threadIdx.x + blockIdx.x * blockDim.x;
        
        if (rowId < rows && colId < cols) {
            int Idx = colId + rowId * cols;
            C[Idx] = A[Idx] + B[Idx];
        }
    }
    """
)


KERNEL_MATRIX_MULTIPLICATION = KernelSpec(
    "MatrixMultiplication",
    r"""
    #define TILE_SIZE 16

    __global__ void MatrixMultiplication(double *A, double *B, double *C, int M, int N, int K)
    {
        __shared__ double tile_A[TILE_SIZE][TILE_SIZE];
        __shared__ double tile_B[TILE_SIZE][TILE_SIZE];

        int tx = threadIdx.x, ty = threadIdx.y;
        int row = blockIdx.y * TILE_SIZE + ty;
        int col = blockIdx.x * TILE_SIZE + tx;
        double value = 0.0;

        for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; ++t) {
            int a_col = t * TILE_SIZE + tx;
            tile_A[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0;

            int b_row = t * TILE_SIZE + ty;
            tile_B[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0;

            __syncthreads();
            
            for (int k = 0; k < TILE_SIZE; ++k) {
                value += tile_A[ty][k] * tile_B[k][tx];
            }

            __syncthreads();
        }

        if (row < M && col < N) {
            C[row * N + col] = value;
        }
    }
    """
)
