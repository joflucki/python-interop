#include <torch/extension.h>
#include "builtin_types.h"
#include "cuda_runtime.h"
#include "cuda.h"

using namespace torch;

__global__ void tensor_add_cuda_kernel(float *__restrict__ result,
                                       const float *__restrict__ a,
                                       const float *__restrict__ b,
                                       int n)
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

Tensor tensor_add_cuda(Tensor a, Tensor b)
{
    Tensor result = torch::zeros_like(a);
    float *resultGM = result.mutable_data_ptr<float>();
    const float *aGM = a.const_data_ptr<float>();
    const float *bGM = b.const_data_ptr<float>();
    int n = a.size(0);

    dim3 dg{14, 1, 1};
    dim3 db{64, 1, 1};

    tensor_add_cuda_kernel<<<dg, db>>>(resultGM, aGM, bGM, n);

    return result;
}
