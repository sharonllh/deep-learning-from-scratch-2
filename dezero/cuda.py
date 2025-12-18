import numpy as np

gpu_enable = True
try:
    import cupy as cp
    cupy = cp
except ImportError:
    gpu_enable = False

from dezero import Variable


# 根据输入x，返回对应的模块
# x: Variable或np.ndarray或cp.ndarray类型
# 返回：np或cp
def get_array_module(x):
    if isinstance(x, Variable):
        x = x.data
    
    if not gpu_enable:
        return np
    
    xp = cp.get_array_module(x)
    return xp


# 将输入x转换为np.ndarray
def as_numpy(x):
    if isinstance(x, Variable):
        x = x.data
    
    if np.isscalar(x):
        return np.array(x)
    elif isinstance(x, np.ndarray):
        return x
    else:
        return cp.asnumpy(x)


# 将输入x转换为cp.ndarray
def as_cupy(x):
    if isinstance(x, Variable):
        x = x.data
    
    if not gpu_enable:
        raise Exception('CuPy cannot be loaded. Install CuPy!')
    
    return cp.asarray(x)