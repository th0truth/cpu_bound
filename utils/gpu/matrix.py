from cuda.core import (
    Device, LaunchConfig,
    Program, ProgramOptions, launch
)
import cupy as cp
import math

from utils.base import MatrixBase
from utils.constants import Matrix2D

from .kernel import KERNEL_MATRIX_ADDITION


class MatrixGPU(MatrixBase):
    def __init__(self, device: int = 0, dtype = cp.double):
        self._device = Device(device)
        self._device.set_current()
        self._stream = self._device.create_stream()
        self._options = ProgramOptions(
            std="c++17", arch=f"sm_{self._device.arch}"
        )
        self._dtype = dtype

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

        prog = self._setup_program(KERNEL_MATRIX_ADDITION[1])

        mod = prog.compile("cubin", name_expressions=(KERNEL_MATRIX_ADDITION[0],))
        matrix_add_kernel = mod.get_kernel(KERNEL_MATRIX_ADDITION[0])
    
        # 16 * 16 = 256 threads
        threads_per_block = (16, 16)  
        
        blocks_x = math.ceil(cols / threads_per_block[0])
        blocks_y = math.ceil(rows / threads_per_block[1])

        config = LaunchConfig(
            grid=(blocks_x, blocks_y, 1),
            block=(threads_per_block[0], threads_per_block[1], 1)
        )

        launch(
            self._stream, config, matrix_add_kernel,
            a.data.ptr, b.data.ptr, c.data.ptr, rows, cols
        )

        self._stream.sync()

        return c

    def multiplication(self, A: Matrix2D, B: Matrix2D):
        raise NotImplementedError(
            "Multiplication method not implemented yet."
        )

    def transpose(self, A: Matrix2D):
        raise NotImplementedError(
            "Transpose method not implemented yet."
        )

    def _setup_program(self, kernel_code, code_type: str = "c++"):
        return Program(
            kernel_code, code_type=code_type, options=self._options
        )

    def sync(self):
        self._stream.sync()