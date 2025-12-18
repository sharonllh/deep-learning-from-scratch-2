# 测试广播功能

import _setup_path
import numpy as np
from dezero import Variable # core

x0 = Variable(np.array([1, 2, 3]))
x1 = Variable(np.array([10]))
y = x0 + x1
print(y) # variable([11 12 13])

y.backward()
print(x0.grad) # variable([1 1 1])
print(x1.grad) # variable([3])