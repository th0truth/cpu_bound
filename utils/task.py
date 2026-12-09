from typing import Optional
import time

from utils import MatrixOp, MatrixBase 


def benchmark(
    rows: int, cols: int,
    operation: MatrixOp, rand: bool = False,
    matrix: Optional[MatrixBase] = None
) -> float:
    if not matrix:
        raise ValueError("Matrix backend is required.")
    
    A = matrix.create(rows, cols, rand=rand)
    B = matrix.create(rows, cols, rand=rand)

    matrix.sync()
    
    start_time = time.perf_counter()

    operation(A, B) 

    matrix.sync()

    end_time = time.perf_counter()

    return end_time - start_time
