from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='tensor_add',
    ext_modules=[
        CUDAExtension(
            name='tensor_add',
            sources=['tensor_add.cpp', 'tensor_add_kernel.cu'],
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
