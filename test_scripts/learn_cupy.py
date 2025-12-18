# 学习CuPy的基本用法
# CuPy是用于在GPU上进行并行计算的库，与NumPy的许多API是相同的

import _setup_path
import cupy as cp
import numpy as np

print('-----CuPy的基本用法----')
x = cp.arange(6).reshape(2, 3)
print(x)
# [[0 1 2]
#  [3 4 5]]

y = x.sum(axis=1)
print(y) # [ 3 12]

# 函数cp.asarray和cp.asnumpy用于转换numpy和cupy的数组
# 使用时，数据会从PC的内存传输到GPU的显存上（或者反方向），这个传输往往会成为深度学习计算的瓶颈
print('-----NumPy和CuPy之间转换多维数组-----')
print('numpy -> cupy:')
n = np.array([1, 2, 3])
c = cp.asarray(n)
print(type(n), type(c)) # <class 'numpy.ndarray'> <class 'cupy.ndarray'>
assert type(c) == cp.ndarray

print('cupy -> numpy:')
c = cp.array([4, 5, 6])
n = cp.asnumpy(c)
print(type(c), type(n)) # <class 'cupy.ndarray'> <class 'numpy.ndarray'>
assert type(n) == np.ndarray

print('-----根据数据返回相应模块-----')
x = np.array([1, 2, 3])
xp = cp.get_array_module(x)
print(xp) # <module 'numpy' from ...
assert(xp == np)

x = cp.array([1, 2, 3])
xp = cp.get_array_module(x)
print(xp)
assert(xp == cp) # <module 'cupy' from ...