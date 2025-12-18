# 测试dezero.functions中的reshape函数

import _setup_path
import numpy as np
from dezero import Variable # core
import dezero.functions as F

# 直接调用reshape函数
x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
y = F.reshape(x, (6,))
print(y) # variable([1 2 3 4 5 6])

y.backward(retain_grad=True)
print(y.grad) # variable([1 1 1 1 1 1])
print(x.grad)
# variable([[1 1 1]
#           [1 1 1]])

# 从Variable对象调用reshape
x = Variable(np.random.randn(1, 2, 3))
y = x.reshape((2, 3))
print(y)
# variable([[ 0.04514032 -1.16366286 -1.12332053]
#           [ 0.12081796  1.13170928 -0.42794675]])

y = x.reshape(2, 3)
print(y) # 输出同上

y = x.reshape([2, 3])
print(y) # 输出同上