# 测试dezero.functions_conv中的函数

import _setup_path
import numpy as np
import dezero.functions as F
from dezero import Variable # core


print('------使用im2col展开输入数据------')
x1 = np.random.rand(1, 3, 7, 7) # 数据的批量大小为1，通道数为3，高为7，宽为7
col1 = F.im2col(x1, kernel_size=5, stride=1, pad=0, to_matrix=True) # 卷积核的通道数为3，高和宽都是5
print(col1.shape) # (9, 75) -> 第二维的大小为75，与卷积核的元素个数（3*5*5）相同

x2 = np.random.rand(10, 3, 7, 7) # 批量大小为10
col2 = F.im2col(x2, kernel_size=(5, 5), stride=(1, 1), pad=(0, 0), to_matrix=True)
print(col2.shape) # (90, 75)

print('-----卷积运算conv2d_simple-----')
N, C, H, W = 1, 5, 15, 15
OC, (KH, KW) = 8, (3, 3)

x = Variable(np.random.randn(N, C, H, W))
W = np.random.randn(OC, C, KH, KW)
y = F.conv2d_simple(x, W, b=None, stride=1, pad=1)
y.backward()

print(y.shape) # (1, 8, 15, 15)
print(x.grad.shape) # (1, 5, 15, 15)
