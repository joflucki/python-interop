#include <torch/extension.h>

torch::Tensor tensor_add_cuda(torch::Tensor a, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tensor_add", &tensor_add_cuda, "Add two tensors using CUDA");
}
