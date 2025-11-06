#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
namespace py = pybind11;

__global__ void vector_add_kernel(float *__restrict__ result, const float *__restrict__ a, const float *__restrict__ b, size_t n)
{
    const int TID = blockIdx.x * blockDim.x + threadIdx.x;
    const int NBTHREADS = blockDim.x * gridDim.x;
    int s = TID;
    while (s < n)
    {
        result[s] = a[s] + b[s];
        s += NBTHREADS;
    }
}

py::array_t<float> add_vectors(const py::array_t<float> a, const py::array_t<float> b)
{
    // Check buffer are the same size
    py::buffer_info buf_a = a.request();
    py::buffer_info buf_b = b.request();

    if (buf_a.size != buf_b.size)
    {
        throw std::runtime_error("Input arrays must have the same size");
    }
    size_t n = buf_a.size;

    // Allocate global memory
    float *d_a, *d_b, *d_result;
    cudaMalloc(&d_a, n * sizeof(float));
    cudaMalloc(&d_b, n * sizeof(float));
    cudaMalloc(&d_result, n * sizeof(float));

    // Copy data from host to device
    cudaMemcpy(d_a, buf_a.ptr, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, buf_b.ptr, n * sizeof(float), cudaMemcpyHostToDevice);

    // Run kernel
    dim3 dg{14, 1, 1};
    dim3 db{64, 1, 1};
    vector_add_kernel<<<dg, db>>>(d_result, d_a, d_b, n);

    // Allocate host memory for the result
    py::array_t<float> result(n);
    py::buffer_info buf_result = result.request();

    // Copy result from device to host
    cudaMemcpy(buf_result.ptr, d_result, n * sizeof(float), cudaMemcpyDeviceToHost);

    // Free memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_result);

    return result;
}