# 测试dezero.layers中的Layer类

import _setup_path
import numpy as np
from dezero import Variable, Parameter # core
from dezero.layers import Layer


print("-----收集参数到_params中----")
layer = Layer()
layer.p1 = Parameter(np.array(1))
layer.p2 = Parameter(np.array(2))
layer.p3 = Variable(np.array(3))
layer.p4 = 'test'

print("参数名：")
print(layer._params) # {'p1', 'p2'}

print("参数名和值：")
# p1 variable(1)
# p2 variable(2)
for name in layer._params:
    print(name, layer.__dict__[name])
    
print("-----参数扁平化-----")
layer = Layer()

l1 = Layer()
l1.p1 = Parameter(np.array(1))

layer.l1 = l1
layer.p2 = Parameter(np.array(2))
layer.p3 = Parameter(np.array(3))

params_dict = {}
layer._flatten_params(params_dict)
print(params_dict) # {'p3': variable(3), 'l1/p1': variable(1), 'p2': variable(2)}
