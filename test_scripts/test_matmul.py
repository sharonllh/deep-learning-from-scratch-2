# 测试dezero.functions中的matmul函数

import _setup_path
import numpy as np
from dezero import Variable # core
import dezero.functions as F

x = Variable(np.random.randn(2, 3))
W = Variable(np.random.randn(3, 4))
y = F.matmul(x, W)
y.backward()

print(y.shape) # (2, 4)
print(x.grad.shape) # (2, 3)
print(W.grad.shape) # (3, 4)