#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

py::list add_vectors(const py::list vec1, const py::list vec2)
{
    if (vec1.size() != vec2.size())
    {
        throw std::invalid_argument("Vectors must be of the same length");
    }
    py::list result(vec1.size());
    for (size_t i = 0; i < vec1.size(); ++i)
    {
        result[i] = vec1[i] + vec2[i];
    }
    return result;
}

PYBIND11_MODULE(vector_add, m)
{
    m.def("add_vectors", &add_vectors, "A function that adds two vectors");
}
