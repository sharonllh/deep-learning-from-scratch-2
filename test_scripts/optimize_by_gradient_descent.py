# 用梯度下降法求解Rosenbrock的最小值

import _setup_path
import numpy as np
from dezero import Variable  # core_simple


# 函数的最小值在(1.0, 1.0)
def rosenbrock(x0, x1):
    y = 100 * (x1 - x0 ** 2) ** 2 + (x0 - 1) ** 2
    return y


x0 = Variable(np.array(0.0))
x1 = Variable(np.array(2.0))

# y = rosenbrock(x0, x1)
# y.backward()
# print(x0.grad, x1.grad) # -2.0 400.0

lr = 0.001  # 学习率
iters = 50000  # 迭代次数

for i in range(iters):
    print(x0, x1)
    y = rosenbrock(x0, x1)

    x0.clear_grad()
    x1.clear_grad()
    y.backward()

    x0.data -= lr * x0.grad
    x1.data -= lr * x1.grad
