from time import time
from typing import List
import numpy as np
import numpy.typing as npt

import torch  # Needed for CUDA extensions
import vector_add


def benchmark():
    """Benchmarks the Python and CUDA implementations.

    Raises:
        AssertionError: If the results are not close.
    """
    print("Benchmarking implementations...")

    # Create two example tensors
    x = np.random.uniform(0, 10, size=100_000_000)
    y = np.random.uniform(0, 10, size=100_000_000)

    # Add the tensors using the CUDA implementation
    print("Benchmarking CUDA...")
    cpp_start = time()
    cpp_result = cpp_add(x, y)
    cpp_time = time() - cpp_start
    print("CUDA benchmarking complete.")

    # Add the tensors using the Python implementation
    print("Benchmarking Python...")
    py_start = time()
    py_result = py_add(list(x), list(y))
    py_time = time() - py_start
    print("Python benchmarking complete.")

    # Assert results are valid
    assert np.allclose(cpp_result, np.array(py_result))

    print("CUDA:\t{:.2f}s".format(cpp_time))
    print("Python:\t{:.2f}s".format(py_time))
    print("Improved time by {:.2f}x".format(py_time / cpp_time))


def validate():
    """Validates the CUDA extension by comparing the results to those of a plain Python implementation.

    Raises:
        AssertionError: If the results are not close.
    """
    print("Validating CUDA implementation...")
    x = np.random.uniform(0, 10, size=500)
    y = np.random.uniform(0, 10, size=500)

    cpp_result = cpp_add(x, y)
    py_result = py_add(list(x), list(y))

    assert np.allclose(cpp_result, np.array(py_result))
    print("Validation succeeded.")


def force_garbage_collection():
    pass


def py_add(x: List[float], y: List[float]) -> list[float]:
    """Adds two tensors together using Python"""
    return [x + y for x, y in zip(x, y)]


def cpp_add(x: npt.NDArray, y: npt.NDArray) -> npt.NDArray:
    """Adds two tensors together using CUDA"""
    return vector_add.add_vectors(x, y)


if __name__ == "__main__":
    validate()
    benchmark()
    force_garbage_collection()
