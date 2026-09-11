"""Cython 构建脚本：把 models 包编译为二进制 .pyd。

用法（在项目根目录 code/code 下执行）：
    python setup_build.py build_ext --inplace --compiler=mingw32

构建成功并验证后，删除 models 下的 .py 源文件和 .c 中间文件，只保留：
    - models/__init__.py（接口声明，无实现细节）
    - models/*.pyd（二进制模块）
"""

from setuptools import setup
from Cython.Build import cythonize

import distutils.cygwinccompiler as _cc
_cc.get_msvcr = lambda: ["msvcrt"]

MODULES = [
    "models/pncn0127.py",
    "models/attention.py",
    "models/mlp.py",
    "models/pn_wrapper.py",
]

_exts = cythonize(
    MODULES,
    compiler_directives={"language_level": 3},
)

for _ext in _exts:
    _ext.extra_compile_args = list(getattr(_ext, "extra_compile_args", [])) + ["-DMS_WIN64"]

setup(
    name="models-bin",
    ext_modules=_exts,
)
