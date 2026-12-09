<p align="center">
  <img src="assets/logo.png" alt="cpu_bound" width="260">
</p>


# cpu_bound

Matrix-operation benchmark comparing **CPU** execution (sequential, threaded,
multiprocessing) with **GPU** execution (custom CUDA kernels), to study the
Python Global Interpreter Lock (GIL), process serialization overhead, and GPU
kernel speedups.

## Overview

`cpu_bound` runs the same operations — matrix addition, multiplication, and
transposition — across four backends:

- **`sequential`** — a single Python thread.
- **`threaded`** — `ThreadPoolExecutor`, constrained by the GIL.
- **`parallel`** — `ProcessPoolExecutor`, true multi-core execution via
  separate interpreters.
- **GPU** — custom CUDA kernels launched through `cuda.core`, with CuPy arrays
  and memory management.

The timing harness (`utils/task.py`) creates the inputs before starting the
clock and synchronizes the device before stopping it, so CPU and GPU timings are
measured on the same basis.

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- NVIDIA GPU with CUDA 13 support (optional)

## Installation

```bash
uv sync

nvidia-smi
python3 -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())"
```

## Usage

```bash
python3 bench.py [options]
```

### Options

| Flag | Long Flag | Description | Default |
| :--- | :--- | :--- | :--- |
| `-r` | `--rows` | Number of rows (required) | — |
| `-c` | `--cols` | Number of columns (required) | — |
| `-o` | `--op` | Operation: `add`, `mult`, `transpose` | `add` |
| | `--random` | Fill matrices with random floats instead of zeros | `False` |
| | `--cpu` | Run on CPU with the default (sequential) mode | — |
| | `--gpu` | Run on the GPU with CUDA kernels | — |
| `-m` | `--mode` | CPU execution mode: `sequential`, `threaded`, `parallel` | `sequential` |
| `-h` | `--help` | Show usage information | — |

A backend selector is required: pass one of `--cpu`, `--gpu`, or `-m MODE`.
`--gpu` and `-m` are mutually exclusive.

### CPU benchmarks

```bash
# Sequential multiplication (baseline)
uv run python bench.py -r 500 -c 500 -o mult --random -m sequential

# Multithreaded multiplication (GIL-bound)
uv run python bench.py -r 500 -c 500 -o mult --random -m threaded

# Multiprocessing multiplication (true multi-core parallelism)
uv run python bench.py -r 500 -c 500 -o mult --random -m parallel
```

### GPU benchmarks

```bash
# CUDA addition
uv run python bench.py -r 500 -c 500 -o add --random --gpu

# CUDA multiplication
uv run python bench.py -r 500 -c 500 -o mult --random --gpu

# CUDA transpose
uv run python bench.py -r 500 -c 500 -o transpose --random --gpu
```

> [!NOTE]
> - **Matrix Multiplication (`mult`)**: Heavy computation heavily outweighs inter-process communication (IPC) costs, so `-m parallel` yields significant speedups.
> - **Matrix Addition (`add`)**: The computation is lightweight, meaning the overhead of serializing (pickling) large matrices between worker processes can make `parallel` slower than `sequential`.
> - **Threads and the GIL**: In standard CPython, `-m threaded` cannot run pure Python bytecode simultaneously on multiple cores due to the Global Interpreter Lock.

## Sample output

```text
2026-12-09 12:26:44,470 - __main__ - INFO - Running 'add' on 500x500 matrices...
2026-12-09 12:26:44,470 - __main__ - INFO - Operation completed in 0.0073 seconds.
```

## Tests

The test suite uses Python's built-in `unittest` framework:

```bash
uv run python -m unittest -v
```

```bash
uv run python -m unittest tests.test_matrix -v
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for
details.
