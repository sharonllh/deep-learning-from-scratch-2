# 测试dezero.datasets中的螺旋数据集

import _setup_path
import numpy as np
import matplotlib.pyplot as plt
import dezero


# train=True返回训练数据，train=False返回测试数据
# 这里处理的是3类分类问题，t的元素值为0、1、2
print("-----使用函数获取螺旋数据集-----")
x, t = dezero.datasets.get_spiral(train=True)

print("数据形状：")
print(x.shape) # (300, 2)
print(t.shape) # (300,)
print(x[10], t[10]) # [-0.12995958 -0.00324155] 1
print(x[110], t[110]) # [ 0.3282343  -0.54941994] 0

print("可视化：")
x_0 = x[t == 0]
x_1 = x[t == 1]
x_2 = x[t == 2]
plt.plot(x_0[:,0], x_0[:,1], linestyle='none', marker='o')
plt.plot(x_1[:,0], x_1[:,1], linestyle='none', marker='x')
plt.plot(x_2[:,0], x_2[:,1], linestyle='none', marker='^')
plt.xlabel('x0')
plt.ylabel('x1')
plt.show()


print("-----使用Dataset类-----")
train_set = dezero.datasets.Spiral(train=True)

print("数据形状：")
print(train_set[0]) # (array([-0.13981389, -0.00721657], dtype=float32), np.int32(1))
print(len(train_set)) # 300

print("提取数据：")
batch_index = [0, 1, 2]
batch = [train_set[i] for i in batch_index]
print(batch) 
# 输出格式为：[(data_0, label_0), (data_1, label_1), (data_2, label_2)]
# 输出值为：[(array([-0.13981389, -0.00721657], dtype=float32), np.int32(1)), (array([0.37049392, 0.5820947 ], dtype=float32), np.int32(1)), (array([ 0.1374263 , -0.17179643], dtype=float32), np.int32(2))]

print("转换为ndarray：")
x = np.array([example[0] for example in batch])
t = np.array([example[1] for example in batch])
print(x.shape) # (3, 2)
print(t.shape) # (3,)



