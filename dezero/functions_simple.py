# 继承自core_simple.Function的函数

import numpy as np
from dezero.core_simple import Function

class Square(Function):
    # 前向传播：y = x^2
    def forward(self, x):
        y = x ** 2
        return y
    
    # 反向传播：dy/dx = 2x
    def backward(self, gy):
        x = self.inputs[0].data
        gx = 2 * x * gy
        return gx

def square(x):
    return Square()(x)


class Exp(Function):
    # 前向传播：y = e^x
    def forward(self, x):
        return np.exp(x)
    
    # 反向传播：dy/dx = e^x
    def backward(self, gy):
        x = self.input.data
        gx = np.exp(x) * gy
        return gx

def exp(x):
    return Exp()(x)


class Sin(Function):
    # 正向传播：y = sin(x)
    def forward(self, x):
        y = np.sin(x)
        return y
    
    # 反向传播：dy/dx = cos(x)
    def backward(self, gy):
        x = self.inputs[0].data
        gx = gy * np.cos(x)
        return gx

def sin(x):
    return Sin()(x)