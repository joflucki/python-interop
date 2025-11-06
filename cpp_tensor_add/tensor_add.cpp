#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include <vector>
#include <chrono>
#include <thread>

// This extension uses the PyTorch C++ API, which the Python library already does.
// This means this custom extension will bring almost no improvement in performance,
// because the Python code already uses some highly optimized C++ code.
torch::Tensor add_tensors(const torch::Tensor& tensor1, const torch::Tensor& tensor2) {
    if (tensor1.sizes() != tensor2.sizes()) {
        throw std::invalid_argument("Tensors must have the same shape");
    }
    return tensor1 + tensor2;
}

PYBIND11_MODULE(tensor_add, m) {
    m.def("add_tensors", &add_tensors);
}
