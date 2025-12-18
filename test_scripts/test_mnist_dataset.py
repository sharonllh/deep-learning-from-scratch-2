# 测试dezero.datasets中的MNIST数据集（手写数字）

import _setup_path
import dezero
import matplotlib.pyplot as plt


print("-----没有数据预处理-----")
train_set = dezero.datasets.MNIST(train=True, transform=None)
test_set = dezero.datasets.MNIST(train=False, transform=None)

print(len(train_set)) # 60000
print(len(test_set)) # 10000

# 图像数据是1个通道，28*28像素的数据
# 标签是作为正确答案的数字的索引（0~9）
x, t = train_set[0]
print(type(x), x.shape) # <class 'numpy.ndarray'> (1, 28, 28)
print(t) # 5

# 显示图像
plt.imshow(x.reshape(28, 28), cmap='gray')
plt.axis('off')
plt.show()
print('label:', t) # label: 5


# 预处理包括：
# 1. 把输入数据的形状从(1, 28, 28)转换为(784,)
# 2. 把输入数据的类型转换为np.float32
# 3. 把输入数据的值除以255.0，因此值在0.0到1.0之间
print("-----有数据预处理-----")
train_set = dezero.datasets.MNIST(train=True) # 默认有预处理
test_set = dezero.datasets.MNIST(train=False) # 默认无预处理

print(len(train_set)) # 60000
print(len(test_set)) # 10000

x, t = train_set[0]
print(type(x), x.shape) # <class 'numpy.ndarray'> (784,)
print(t) # 5