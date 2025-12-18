# 测试dezero.functions中的get_item函数

import _setup_path
import numpy as np
from dezero import Variable # core
import dezero.functions as F


print("-----取第一行元素-----")
x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
y = F.get_item(x, 1)
print(y) # variable([4 5 6])

y.backward()
print(x.grad)
# variable([[0 0 0]
#           [1 1 1]])

print("-----多次提取元素-----")
x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
indices = np.array([0, 0, 1])
y = F.get_item(x, indices)
print(y)
# variable([[1 2 3]
#           [1 2 3]
#           [4 5 6]])

print("-----作为Variable的方法使用-----")
x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
y = x[1]
print(y) # variable([4 5 6])

y = x[:, 2]
print(y) # variable([3 6])