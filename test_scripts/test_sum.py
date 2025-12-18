# 测试dezero.functions中的sum函数

import _setup_path
import numpy as np
from dezero import Variable # core
import dezero.functions as F

print("-----输入为向量-----")
x = Variable(np.array([1, 2, 3, 4, 5, 6]))
y = F.sum(x)
print(y) # variable(21)

y.backward()
print(x.grad) # variable([1 1 1 1 1 1])

print("-----输入为矩阵-----")
x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
y = F.sum(x)
print(y)

y.backward() # variable(21)
print(x.grad)
# variable([[1 1 1]
#           [1 1 1]])

print("-----指定axis-----")
x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
y = F.sum(x, axis=0)
print(y) # variable([5 7 9])

y.backward()
print(x.grad)
# variable([[1 1 1]
#           [1 1 1]])

print("-----指定keepdims-----")
x = Variable(np.random.randn(2, 3, 4, 5))
y = x.sum(keepdims=True)
print(y) # variable([[[[-2.59276081]]]])
print(y.shape) # (1, 1, 1, 1)