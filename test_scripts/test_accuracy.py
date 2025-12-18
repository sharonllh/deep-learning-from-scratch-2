# 测试dezero.functions中的accuracy函数

import _setup_path
import numpy as np
import dezero.functions as F


y = np.array([[0.2, 0.8, 0], [0.1, 0.9, 0], [0.8, 0.1, 0.1]])
t = np.array([1, 2, 0])
acc = F.accuracy(y, t)
print(acc) # variable(0.6666666666666666)