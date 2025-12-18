# 计算数值梯度，可用于梯度验证

import _setup_path
import numpy as np
from dezero import Variable, as_array # core_simple
from dezero.functions_simple import square, exp

# f: 函数
# x: 输入变量，为Variable类型
# 返回：函数f在x点的导数，用中心差分来计算
def numerical_diff(f, x, eps=1e-4):
    x0 = Variable(as_array(x.data - eps))
    x1 = Variable(as_array(x.data + eps))
    y0 = f(x0)
    y1 = f(x1)
    return (y1.data - y0.data) / (2 * eps)

if __name__ == '__main__':
    print("-----square函数-----")
    f = lambda x: square(x)
    x = Variable(np.array(2.0))
    dy = numerical_diff(f, x)
    print(dy) # 4.000000000004


    print("-----复合函数-----")
    f = lambda x: square(exp(square(x)))
    x = Variable(np.array(0.5))
    dy = numerical_diff(f, x)
    print(dy) # 3.2974426293330694