# 测试dezero.functions中的dropout函数

import _setup_path
import numpy as np
import dezero.functions as F
from dezero import test_mode # core


x = np.ones(5)
print(x) # [1. 1. 1. 1. 1.]

# 训练时
y = F.dropout(x)
print(y) # variable([0. 2. 0. 0. 0.])

# 测试时
with test_mode():
    y = F.dropout(x)
    print(y) # variable([1. 1. 1. 1. 1.])