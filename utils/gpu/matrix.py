from functools import cached_property

from cuda.core import (
    Device, LaunchConfig,
    Program, ProgramOptions, launch
)
import cupy as cp
import math

from utils.base import MatrixBase
from utils.constants import Matrix2D

from .kernel import (
    KernelSpec,
    KERNEL_MATRIX_ADDITION,
    KERNEL_MATRIX_MULTIPLICATION,
    KERNEL_MATRIX_TRANSPOSE
)


class MatrixGPU(MatrixBase):
    def __init__(self, device: int = 0, dtype = cp.double):
        self._device = Device(device)
        self._device.set_current()
        self._stream = self._device.create_stream()
        self._options = ProgramOptions(
            std="c++17", arch=f"sm_{self._device.arch}"
        )
        self._dtype = dtype

    def sync(self):
        self._stream.sync()
        cp.cuda.Device().synchronize()

    def create(
        self, rows: int, cols: int, *, rand: bool = False
    ) -> Matrix2D:
        if rand:
            return cp.random.rand(rows, cols, dtype=self._dtype)

        return cp.zeros((rows, cols), dtype=self._dtype)

    def addition(
        self, A: Matrix2D, B: Matrix2D
    ) -> Matrix2D:
        self._validate_addition(A, B)

        a = cp.asarray(A, dtype=self._dtype)
        b = cp.asarray(B, dtype=self._dtype)
        c = cp.empty_like(a)
        
        rows, cols = a.shape

        config = self._allocate_threads(rows, cols)

        launch(
            self._stream, config, self._add_kernel,
            a.data.ptr, b.data.ptr, c.data.ptr, rows, cols
        )

        return c

    def multiplication(self, A: Matrix2D, B: Matrix2D):
        self._validate_multiplication(A, B)

        a = cp.asarray(A, dtype=self._dtype)
        b = cp.asarray(B, dtype=self._dtype)

        M, K = a.shape
        _, N = b.shape

        c = cp.empty((M, N), dtype=self._dtype)

        config = self._allocate_threads(M, N)
        
        launch(
            self._stream, config, self._mul_kernel,
            a.data.ptr, b.data.ptr, c.data.ptr, M, N, K
        )

        return c

    def transpose(self, A: Matrix2D):
        a = cp.asarray(A, dtype=self._dtype)
        c = cp.empty((a.shape[1], a.shape[0]), dtype=self._dtype)

        rows, cols = a.shape

        config = self._allocate_threads(rows, cols)

        launch(
            self._stream, config, self._transpose_kernel,
            a.data.ptr, c.data.ptr, rows, cols
        )

        return c

    def _compile_kernel(self, spec: KernelSpec, code_type: str = "c++"):
        prog = Program(spec.code, code_type=code_type, options=self._options)
        mod = prog.compile("cubin", name_expressions=(spec.name,))

        return mod.get_kernel(spec.name)

    def _allocate_threads(self, rows: int, cols: int):
        threads_per_block = (16, 16)  
        
        blocks_x = math.ceil(cols / threads_per_block[0])
        blocks_y = math.ceil(rows / threads_per_block[1])

        return LaunchConfig(
            grid=(blocks_x, blocks_y, 1),
            block=(threads_per_block[0], threads_per_block[1], 1)
        )

    @cached_property
    def _add_kernel(self):
        return self._compile_kernel(KERNEL_MATRIX_ADDITION)

    @cached_property
    def _mul_kernel(self):
        return self._compile_kernel(KERNEL_MATRIX_MULTIPLICATION)

    @cached_property
    def _transpose_kernel(self):
        return self._compile_kernel(KERNEL_MATRIX_TRANSPOSE)
