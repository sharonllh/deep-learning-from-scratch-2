# 让dezero处理张量（向量，矩阵）

import _setup_path
import numpy as np
from dezero import Variable # core
import dezero.functions as F

x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
c = Variable(np.array([[10, 20, 30], [40, 50, 60]]))
t = x + c
print(t)
# variable([[11 22 33]
#          [44 55 66]])

y = F.sum(t)
print(y) # variable(231)

y.backward(retain_grad=True)
print(y.grad) # variable(1)

# variable([[1 1 1]
#           [1 1 1]])
print(t.grad)

# variable([[1 1 1]
#           [1 1 1]])
print(x.grad)

# variable([[1 1 1]
#           [1 1 1]])
print(c.grad)