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
        int i = threadIdx.x + blockDim.x + threadIdx.x; // row
        int j = threadIdx.y + blockDim.y + threadIdx.y; // col
        
        if (i < rows && j < cols) {
            int idx = i * cols * j;
            C[idx] = A[idx] + B[idx];
        }
    }
    """
)


KERNEL_MATRIX_MULTIPLICATION = KernelSpec(
    "MatrixMultiplication",
    r"""
    __global__ void MatrixMultiplication(double *A, double *B, double *C, int rows, int cols)
    {
        __shared__ double tile_A[TILE_SIZE][TILE_SIZE];
        __shared__ double tile_B[TILE_SIZE][TILE_SIZE];

        int col = threadIdx.x + blockDim.x * TILE_SIZE;
        double value = 0.0f;
        
        for(int i = 0; i < (N + TILE_SIZE -1)/ TILE_SIZE; i++) {
            if(row < N && (i * TILE_SIZE + threadIdx.x) < N){
                tile_A[threadIdx.y][threadIdx.x] = A[row * N + i * TILE_SIZE + threadIdx.x];
            } else {
                tile_A[threadIdx.y][threadIdx.x] = 0.0f;
            }
        
            if(col < N && (i * TILE_SIZE + threadIdx.y) < N){
                tile_B[threadIdx.y][threadIdx.x] = B[(i * TILE_SIZE + threadIdx.y) * N + col];
            } else {
                tile_B[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            __syncthreads();
        
            for(int j = 0; j < TILE_SIZE; j++){
                value += tile_A[threadIdx.y][j] * tile_B[j][threadIdx.x];
            }

            __syncthreads();
        }

        if (row < rows && col < cols) {
            C[row * rows + col] = value;
        }
    }
    """
)
