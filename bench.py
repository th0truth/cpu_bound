from utils import (
    MatrixSequentially, MatrixThreading,
    MatrixParallel, MatrixGPU,
    cpu_bound, setup_logging, get_logger, options
)


setup_logging()
logger = get_logger(__name__)


def main():
    args = options()

    if args.cpu and args.mode:
        match args.mode:
            case "sequential":
                matrix = MatrixSequentially()
            case "threaded":
                matrix = MatrixThreading()
            case "parallel":
                matrix = MatrixParallel()
            case _:
                raise ValueError(f"Unknown mode: {args.mode}")

    if args.gpu and not args.mode:
        matrix = MatrixGPU()

    operations = {
        "add": matrix.addition,
        "mult": matrix.multiplication,
        "transpose": lambda A, B: matrix.transpose(A)
    }

    selected_op = operations[args.op]

    logger.info(
        f"Running '{args.op}' on {args.rows}x{args.cols} matrices..."
    )
    
    elapsed = cpu_bound(
        args.rows, args.cols, selected_op, args.random, matrix
    )

    logger.info(f"Operation completed in {elapsed:.4f} seconds.")


if __name__ == "__main__":
    main()
