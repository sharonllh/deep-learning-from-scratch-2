# 使用dezero解决线性回归问题
# 目标：找到一条拟合数据的直线y = Wx + b，使预测值和数据之间的均方误差最小

import _setup_path
import numpy as np
from dezero import Variable # core
import dezero.functions as F

# 玩具数据集
np.random.seed(0) # 设置种子，使随机数可重现
x = np.random.rand(100, 1)
y = 5 + 2 * x + np.random.rand(100, 1)

W = Variable(np.zeros((1, 1))) # 形状为(1, 1)
b = Variable(np.zeros(1)) # 形状为(1,)

def predict(x):
    y = F.matmul(x, W) + b
    return y

# 计算均方误差
def mean_squared_error(x0, x1):
    diff = x0 - x1
    return F.sum(diff ** 2) / len(diff)

# 梯度下降法求解使均方误差最小的W和b
lr = 0.1
iters = 100

for i in range(iters):
    # y_pred = predict(x)
    # y_pred = F.linear_simple(x, W, b)
    y_pred = F.linear(x, W, b)
    
    # loss = mean_squared_error(y, y_pred)
    # loss = F.mean_squared_error_simple(y, y_pred)
    loss = F.mean_squared_error(y, y_pred)
    
    W.clear_grad()
    b.clear_grad()
    loss.backward()
    
    W.data -= lr * W.grad.data # 更新参数时，在.data上进行，因为不需要创建计算图
    b.data -= lr * b.grad.data
    print(W, b, loss) # 最终结果为：variable([[2.11807369]]) variable([5.46608905]) variable(0.07908606512411756)