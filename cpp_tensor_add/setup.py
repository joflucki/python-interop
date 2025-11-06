from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='tensor_add',
    ext_modules=[
        CppExtension('tensor_add', ['tensor_add.cpp']),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
