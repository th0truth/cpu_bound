from typing import Optional
import time

from utils import MatrixOp, MatrixBase 


def cpu_bound(
    rows: int, cols: int,
    operation: MatrixOp, rand: bool = False,
    matrix: Optional[MatrixBase] = None
) -> float:
    A = matrix.create(rows, cols, rand=rand)
    B = matrix.create(rows, cols, rand=rand)
    
    start_time = time.perf_counter()

    operation(A, B) 

    end_time = time.perf_counter()

    return end_time - start_time
