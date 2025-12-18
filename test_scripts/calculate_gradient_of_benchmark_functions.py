# 对优化问题中的几个基准测试函数进行求导

import _setup_path
import numpy as np
from dezero import Variable # core_simple
from test_scripts.calculate_numerical_diff import numerical_diff

def sphere(x, y):
    z = x**2 + y**2
    return z

def matyas(x, y):
    z = 0.26 * (x**2 + y**2) - 0.48 * x * y
    return z

def goldstein(x, y):
    z = (
        1 + (x + y + 1) ** 2 * (19 - 14 * x + 3 * x**2 - 14 * y + 6 * x * y + 3 * y**2)
    ) * (
        30
        + (2 * x - 3 * y) ** 2
        * (18 - 32 * x + 12 * x**2 + 48 * y - 36 * x * y + 27 * y**2)
    )
    return z

if __name__ == '__main__':
    print("-----sphere-----")
    x = Variable(np.array(1.0))
    y = Variable(np.array(1.0))
    z = sphere(x, y)
    z.backward()
    print(x.grad, y.grad) # 2.0 2.0


    print("-----matyas-----")
    x = Variable(np.array(1.0))
    y = Variable(np.array(1.0))
    z = matyas(x, y)
    z.backward()
    print(x.grad, y.grad) # 0.040000000000000036 0.040000000000000036


    print("-----goldstein-----")
    x = Variable(np.array(1.0))
    y = Variable(np.array(1.0))
    z = goldstein(x, y)
    z.backward()
    print(x.grad, y.grad) # -5376.0 8064.0

    print("梯度验证：")
    fx = lambda xx: goldstein(xx, y)
    dx = numerical_diff(fx, x)

    fy = lambda yy: goldstein(x, yy)
    dy = numerical_diff(fy, y)

    print(dx, dy) # -5376.000086565682 8064.00027424047