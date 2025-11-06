from time import time
import vector_add
from typing import List
import numpy as np


def benchmark():
    """Benchmarks the Python and C++ implementations.

    Raises:
        AssertionError: If the results are not close.
    """
    print("Benchmarking implementations...")

    # Create two example tensors
    x = list(np.random.uniform(0, 10, size=100_000_000))
    y = list(np.random.uniform(0, 10, size=100_000_000))

    # Add the tensors using the C++ implementation
    print("Benchmarking C++...")
    cpp_start = time()
    cpp_result = cpp_add(x, y)
    cpp_time = time() - cpp_start
    print("C++ benchmarking complete.")

    # Add the tensors using the Python implementation
    print("Benchmarking Python...")
    py_start = time()
    py_result = py_add(x, y)
    py_time = time() - py_start
    print("Python benchmarking complete.")

    # Assert results are valid
    assert np.allclose(np.array(cpp_result), np.array(py_result))

    print("C++:\t{:.2f}s".format(cpp_time))
    print("Python:\t{:.2f}s".format(py_time))
    print("Improved time by {:.2f}x".format(py_time / cpp_time))


def validate():
    """Validates the C++ extension by comparing the results to those of a plain Python implementation.

    Raises:
        AssertionError: If the results are not close.
    """
    print("Validating C++ implementation...")
    x = list(np.random.uniform(0, 10, size=500))
    y = list(np.random.uniform(0, 10, size=500))

    cpp_result = cpp_add(x, y)
    py_result = py_add(x, y)

    assert np.allclose(np.array(cpp_result), np.array(py_result))
    print("Validation succeeded.")


def force_garbage_collection():
    pass


def py_add(x: List[float], y: List[float]) -> List[float]:
    """Adds two tensors together using Python"""
    return [x + y for x, y in zip(x, y)]


def cpp_add(x: List[float], y: List[float]) -> List[float]:
    """Adds two tensors together using C++"""
    return vector_add.add_vectors(x, y)


if __name__ == "__main__":
    validate()
    benchmark()
    force_garbage_collection()
