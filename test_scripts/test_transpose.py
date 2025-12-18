# 测试dezero.functions中的transpose函数

import _setup_path
import numpy as np
from dezero import Variable # core
import dezero.functions as F

# 直接调用transpose函数
x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
y = F.transpose(x)
print(y)
# variable([[1 4]
#           [2 5]
#           [3 6]])

y.backward()
print(x.grad)
# variable([[1 1 1]
#           [1 1 1]])

# 从Variable调用transpose函数
x = Variable(np.random.randn(2, 3))
y = x.transpose()
print(y)
# variable([[-1.42368789  0.19691985]
#           [-0.56611985  0.44928566]
#           [ 0.43216825  0.35268786]])

y = x.T
print(y) # 输出同上