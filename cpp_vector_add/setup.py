from setuptools import setup, Extension
import pybind11

ext_modules = [
    Extension(
        'vector_add',
        ['vector_add.cpp'],
        include_dirs=[pybind11.get_include()],
        language='c++'
    ),
]

setup(
    name='vector_add',
    version='0.1',
    description='A Python module for vector addition implemented in C++',
    ext_modules=ext_modules,
    install_requires=['pybind11'],
)
