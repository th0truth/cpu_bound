import math

from cuda.core import (
    Device, LaunchConfig,
    Program, ProgramOptions, launch
)
import cupy as cp

from kernel import KERNEL_MATRIX_ADDITION


# -----------------------------
# Initialize GPU
# -----------------------------
gpu = Device(0)
gpu.set_current()
stream = gpu.create_stream()

program_options = ProgramOptions(
    std="c++17", arch=f"sm_{gpu.arch}"
)

# -----------------------------
# Matrix Size
# -----------------------------
N = 1024
total_elements = N**2

# -----------------------------
# Allocate & initialize on GPU
# -----------------------------
A = cp.random.rand(N, N).astype(cp.float32)
B = cp.random.rand(N, N).astype(cp.float32)
C = cp.zeros((N, N), dtype=cp.float32)

# -----------------------------
# Compile the kernel
# -----------------------------
prog = Program(
    KERNEL_MATRIX_ADDITION,
    code_type="c++",
    options=program_options
)
mod = prog.compile("cubin", name_expressions=("MatrixAddition",))
matrix_addition_kernel = mod.get_kernel("MatrixAddition")

# -----------------------------
# Launch configuration (2D)
# -----------------------------
threads_per_block = (16, 16)                    # 16 * 16 = 256 threads
blocks_x = math.ceil(N / threads_per_block[0])
blocks_y = math.ceil(N / threads_per_block[1])

config = LaunchConfig(
    grid=(blocks_x, blocks_y, 1),
    block=(threads_per_block[0], threads_per_block[1], 1)
)
launch(
    stream, config, matrix_addition_kernel,
    A.data.ptr, A.data.ptr, A.data.ptr, N
)

stream.sync()

# -----------------------------
# Verify result
# -----------------------------
print("Max error:", cp.max(cp.abs(C - (A + B))))
print("C[0,0] =", C[0, 0])
print("Expected ≈", A[0, 0] + B[0, 0])