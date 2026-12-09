from utils import (
    MatrixSequentially, MatrixThreading, MatrixParallel, MatrixGPU,
    benchmark, options, setup_logging, get_logger
)


setup_logging()
logger = get_logger(__name__)


def main():
    args = options()
    
    if args.gpu:
        matrix = MatrixGPU()
    else:
        match args.mode:
            case "sequential":
                matrix = MatrixSequentially()
            case "threaded":
                matrix = MatrixThreading()
            case "parallel":
                matrix = MatrixParallel()
            case _:
                raise ValueError(f"Unknown mode: {args.mode}")

    operations = {
        "add": matrix.addition,
        "mult": matrix.multiplication,
        "transpose": lambda A, B: matrix.transpose(A)
    }

    selected_op = operations[args.op]

    logger.info(
        f"Running '{args.op}' on {args.rows}x{args.cols} matrices..."
    )
    
    elapsed = benchmark(
        args.rows, args.cols, selected_op, args.random, matrix
    )

    logger.info(f"Operation completed in {elapsed:.4f} seconds.")


if __name__ == "__main__":
    main()
