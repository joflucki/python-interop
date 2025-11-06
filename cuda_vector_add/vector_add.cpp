#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

py::array_t<float> add_vectors(const py::array_t<float> a, const py::array_t<float> b);

PYBIND11_MODULE(vector_add, m) {
    m.doc() = "CUDA vector addition";
    m.def("add_vectors", &add_vectors);
}
