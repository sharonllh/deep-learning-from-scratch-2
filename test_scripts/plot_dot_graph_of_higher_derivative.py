# 绘制tanh的高阶导数的计算图

import _setup_path
import numpy as np
from dezero import Variable # core
from dezero.utils import plot_dot_graph
import dezero.functions as F

x = Variable(np.array(1.0))
y = F.tanh(x)
x.name = 'x'
y.name = 'y'
y.backward(create_graph=True)

# iters = 0: 一阶导数
# iters = 1: 二阶导数
# iters = 2: 三阶导数
iters = 2

for i in range(iters):
    gx = x.grad
    x.clear_grad()
    gx.backward(create_graph=True)

# 绘制计算图，i阶导数的计算图保存在tanh_i.png中
# i阶导数的计算图在i-1阶导数的计算图的基础上被创建
gx = x.grad
gx.name = 'gx' + str(iters+1)
plot_dot_graph(gx, verbose=False, to_file=f'test_scripts/tanh_{iters+1}.png')