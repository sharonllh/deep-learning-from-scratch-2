# 用牛顿法求解y=x^4-2x^2的最小值
# 牛顿法更新x: x = x - f'(x)/f''(x)

import _setup_path
import numpy as np
from dezero import Variable # core

# 函数的最小值在x=-1和x=1两处
def f(x):
    y = x ** 4 - 2 * x ** 2
    return y

# # 函数f(x)的二阶导数
# def gx2(x):
#     return 12 * x ** 2 - 4

x = Variable(np.array(2.0))
iters = 10
    
for i in range(iters):
    print(i, x) # 迭代7次就找到了最小值
    y = f(x)
        
    # 一阶导数
    x.clear_grad()
    y.backward(create_graph=True)        
    gx = x.grad
        
    # 二阶导数
    x.clear_grad()
    gx.backward()
    gx2 = x.grad
        
    # x.data -= x.grad / gx2(x.data)
        
    # 牛顿法更新x
    x.data -= gx.data / gx2.data