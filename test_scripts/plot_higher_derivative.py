# 求解sin函数的高阶导数，并绘制曲线

import _setup_path
import numpy as np
import matplotlib.pyplot as plt
from dezero import Variable # core
import dezero.functions as F

# x = Variable(np.array(1.0))
# y = F.sin(x)
# y.backward(create_graph=True)

# for i in range(3):
#     gx = x.grad
#     x.clear_grad()
#     gx.backward(create_graph=True)
    
#     # 1阶导数：variable(0.5403023058681398)
#     # 2阶导数：variable(-0.8414709848078965)
#     # 3阶导数：variable(-0.5403023058681398)
#     print(f'{i+1}阶导数：{gx}')

x = Variable(np.linspace(-7, 7, 200)) # 在区间[-7, 7]内，生成包含200个等距点的一维数组
y = F.sin(x)
y.backward(create_graph=True)

logs = [y.data]

for i in range(3):
    gx = x.grad
    logs.append(gx.data)
    x.clear_grad()
    gx.backward(create_graph=True)

# 绘制图像
labels = ["y=sin(x)", "y'(x)", "y''(x)", "y'''(x)"]
for i, v in enumerate(logs):
    plt.plot(x.data, logs[i], label=labels[i])
plt.legend(loc='lower right')
plt.show()

