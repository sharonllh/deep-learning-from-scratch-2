# 对反向传播的计算过程再次进行反向传播，称为double backprop
# 利用double backprop，可以求出导数的式子，然后再次求导
# 例如：y = x^2, z = (dy/dx)^3 + y，求dz/dx (= 24x^2 + 2x)

import _setup_path
import numpy as np
from dezero import Variable # core

x = Variable(np.array(2.0))
y = x ** 2
y.backward(create_graph=True)
gx = x.grad

z = gx ** 3 + y
x.clear_grad()
z.backward()
print(x.grad) # variable(100.0)