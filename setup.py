from setuptools import setup
from Cython.Build import cythonize


py_files = ["newRegistration.py"]
setup(
    ext_modules=cythonize(py_files)
)