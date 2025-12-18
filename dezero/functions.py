# 继承自core.Function的函数

import numpy as np
from dezero import Function, Variable
from dezero import as_variable, as_array
import dezero.utils as utils
from dezero import cuda
from dezero import Config


class Exp(Function):
    # 前向传播：y = e^x
    def forward(self, x):
        # y = np.exp(x)
        xp = cuda.get_array_module(x)
        y = xp.exp(x)
        return y
    
    # 反向传播：dy/dx = e^x
    def backward(self, gy):
        x = self.input
        gx = exp(x) * gy
        return gx

def exp(x):
    return Exp()(x)


class Log(Function):
    def forward(self, x):
        # y = np.log(x)
        xp = cuda.get_array_module(x)
        y = xp.log(x)
        return y

    def backward(self, gy):
        x, = self.inputs
        gx = gy / x
        return gx

def log(x):
    return Log()(x)
    

class Sin(Function):
    # 正向传播：y = sin(x)
    def forward(self, x):
        # y = np.sin(x)
        xp = cuda.get_array_module(x)
        y = xp.sin(x)
        return y
    
    # 反向传播：dy/dx = cos(x)
    def backward(self, gy):
        x, = self.inputs # x, 表示单元素解包，即self.inputs是只包含一个元素的列表
        gx = gy * cos(x) # x为Variable，因此不能用np.cos函数
        return gx

def sin(x):
    return Sin()(x)


class Cos(Function):
    # 前向传播：y = cos(x)
    def forward(self, x):
        # y = np.cos(x)
        xp = cuda.get_array_module(x)
        y = xp.cos(x)
        return y
    
    # 后向传播：dy/dx = -sin(x)
    def backward(self, gy):
        x, = self.inputs
        gx = gy * -sin(x)
        return gx

def cos(x):
    return Cos()(x)


class Tanh(Function):
    # 正向传播: y = tanh(x)
    def forward(self, x):
        # y = np.tanh(x)
        xp = cuda.get_array_module(x)
        y = xp.tanh(x)
        return y
    
    # 反向传播：dy/dx = 1 - tanh(x)^2 = 1 - y^2
    def backward(self, gy):
        y = self.outputs[0]()
        gx = gy * (1 - y ** 2)
        return gx

def tanh(x):
    return Tanh()(x)


# 改变张量的形状
class Reshape(Function):
    def __init__(self, shape):
        self.shape = shape
    
    # 正向传播：改变输入张量的形状
    # self.x_shape -> 原形状
    # self.shape -> 改变后的形状
    def forward(self, x):
        self.x_shape = x.shape
        y = x.reshape(self.shape) # numpy的reshape函数
        return y
    
    # 反向传播：不改变输出端梯度的值，只改变其形状
    def backward(self, gy):
        return reshape(gy, self.x_shape) # 当前reshape函数

# 输入为ndarray或Variable，输出为Variable
def reshape(x, shape):
    if x.shape == shape:
        return as_variable(x)    
    return Reshape(shape)(x)


# # 矩阵转置
# class Transpose(Function):
#     # 正向传播：将输入矩阵进行转置
#     def forward(self, x):
#         # y = np.transpose(x) # 调用ndarray中的函数
#         xp = cuda.get_array_module(x)
#         y = xp.transpose(x)
#         return y
    
#     # 反向传播：不改变输出端梯度的值，只将其进行转置
#     def backward(self, gy):
#         gx = transpose(gy) # 调用当前函数
#         return gx

# def transpose(x):
#     return Transpose()(x)


class Transpose(Function):
    def __init__(self, axes=None):
        self.axes = axes

    def forward(self, x):
        y = x.transpose(self.axes)
        return y

    def backward(self, gy):
        if self.axes is None:
            return transpose(gy)

        axes_len = len(self.axes)
        inv_axes = tuple(np.argsort([ax % axes_len for ax in self.axes]))
        return transpose(gy, inv_axes)


def transpose(x, axes=None):
    return Transpose(axes)(x)


class Sum(Function):
    def __init__(self, axis, keepdims):
        self.axis = axis # 指定求和时的轴，例如：axis=0为按列求和，axis=1为按行求和, axis=None为所有元素求和
        self.keepdims = keepdims # 指定输入和输出是否应具有相同的维度（轴的数量）
    
    # 正向传播：将输入矩阵x的元素相加
    def forward(self, x):
        self.x_shape = x.shape
        y = x.sum(axis=self.axis, keepdims=self.keepdims)
        return y
    
    # 反向传播：按self.x_shape来复制输出梯度gy
    def backward(self, gy):
        gy = utils.reshape_sum_backward(gy, self.x_shape, self.axis, self.keepdims) # 调整gy的形状
        gx = broadcast_to(gy, self.x_shape)
        return gx

def sum(x, axis=None, keepdims=False):
    return Sum(axis, keepdims)(x)


# 按指定形状来复制矩阵
class BroadcastTo(Function):
    def __init__(self, shape):
        self.shape = shape
    
    # 正向传播：按self.shape来复制输入矩阵x
    def forward(self, x):
        self.x_shape = x.shape
        # y = np.broadcast_to(x, self.shape)
        xp = cuda.get_array_module(x)
        y = xp.broadcast_to(x, self.shape)
        return y
    
    # 反向传播：将输出梯度gy按特定轴求和，使结果的形状和self.x_shape一样
    def backward(self, gy):
        gx = sum_to(gy, self.x_shape)
        return gx

def broadcast_to(x, shape):
    if x.shape == shape:
        return as_variable(x)
    return BroadcastTo(shape)(x)


# 对矩阵进行求和，使结果为指定形状
class SumTo(Function):
    def __init__(self, shape):
        self.shape = shape
    
    # 正向传播：将输入矩阵x进行求和，使结果的形状为self.shape
    def forward(self, x):
        self.x_shape = x.shape
        y = utils.sum_to(x, self.shape)
        return y
    
    # 反向传播：将输出梯度gy按照self.x_shape进行复制
    def backward(self, gy):
        gx = broadcast_to(gy, self.x_shape)
        return gx

def sum_to(x, shape):
    if x.shape == shape:
        return as_variable(x)
    return SumTo(shape)(x)


# 矩阵乘法
class MatMul(Function):
    # 正向传播：y = x * W
    def forward(self, x, W):
        y = x.dot(W) # 也可以用np.dot(x, W)
        return y
    
    # 反向传播：gx = gy * transpose(W), gW = transpose(x) * gy
    def backward(self, gy):
        x, W = self.inputs
        gx = matmul(gy, W.T)
        gW = matmul(x.T, gy)
        return gx, gW

def matmul(x, W):
    return MatMul()(x, W)


# 均方误差，x0和x1都是向量
# 该实现的问题是，计算图中有3个中间变量，会一直保存在内存中
def mean_squared_error_simple(x0, x1):
    diff = x0 - x1
    return sum(diff ** 2) / len(diff)

# 均方误差，相比于mean_squared_error_simple，计算图中没有中间变量，更加节省内存
# 在回归问题中，常使用均方误差作为损失函数
class MeanSquaredError(Function):
    def forward(self, x0, x1):
        diff = x0 - x1
        y = (diff ** 2).sum() / len(diff)
        return y
    
    def backward(self, gy):
        x0, x1 = self.inputs
        diff = x0 - x1
        gx0 = gy * diff * (2.0 / len(diff))
        gx1 = -gx0
        return gx0, gx1

def mean_squared_error(x0, x1):
    return MeanSquaredError()(x0, x1)


# 线性变换，该实现会产生中间变量t，一直保存在计算图中
def linear_simple(x, W, b=None):
    t = matmul(x, W)
    if b is None:
        return t
    
    y = t + b
    
    # 删除t.data（引用计数变为0，被python解释器删除），节省内存
    # 反向传播时不需要用到t.data，所以可以删除
    t.data = None
    
    return y

# 线性变换，与linear_simple相比，计算图中没有中间变量，更加节省内存
class Linear(Function):
    def forward(self, x, W, b=None):
        y = x.dot(W)
        if b is not None:
            y += b
        return y
    
    def backward(self, gy):
        x, W, b = self.inputs
        gx = matmul(gy, W.T)
        gW = matmul(x.T, gy)
        gb = None if b.data is None else sum_to(gy, b.shape)
        return gx, gW, gb

def linear(x, W, b=None):
    return Linear()(x, W, b)


# 激活函数sigmoid，计算图中有中间变量，占用内存
def sigmoid_simple(x):
    x = as_variable(x)
    y = 1 / (1 + exp(-x))
    return y

# 激活函数sigmoid，计算图中没有中间变量，节省内存
class Sigmoid(Function):
    def forward(self, x):
        # y = 1 / (1 + np.exp(-x))
        xp = cuda.get_array_module(x)
        y = 1 / (1 + xp.exp(-x))
        return y
    
    def backward(self, gy):
        y = self.outputs[0]()
        gx = gy * y * (1 - y)
        return gx

def sigmoid(x):
    return Sigmoid()(x)


# 激活函数ReLU
class ReLU(Function):
    def forward(self, x):
        # y = np.maximum(x, 0.0)
        xp = cuda.get_array_module(x)
        y = xp.maximum(x, 0.0)
        return y
    
    def backward(self, gy):
        x, = self.inputs
        mask = x.data > 0
        gx = gy * mask
        return gx

def relu(x):
    return ReLU()(x)


# softmax函数，用于将神经网络的输出变换为概率
def softmax_simple(x, axis=1):
    x = as_variable(x)
    y = exp(x)
    sum_y = sum(y, axis=axis, keepdims=True)
    return y / sum_y

class Softmax(Function):
    def __init__(self, axis=1):
        self.axis = axis
    
    def forward(self, x):
        y = x - x.max(axis=self.axis, keepdims=True) # 防止溢出
        # y = np.exp(x)
        xp = cuda.get_array_module(x)
        y = xp.exp(x)
        sum_y = y.sum(axis=self.axis, keepdims=True)
        return y / sum_y
    
    def backward(self, gy):
        y = self.outputs[0]()
        gx = y * gy
        sumdx = gx.sum(axis=self.axis, keepdims=True)
        gx -= y * sumdx
        return gx

def softmax(x, axis=1):
    return Softmax(axis)(x)


# 交叉熵误差
# 在多分类问题中，常使用交叉熵误差作为损失函数
# x: 神经网络中，使用softmax函数前的输出
# t: 训练数据，即正确类别的编号
def softmax_cross_entropy_simple(x, t):
    x, t = as_variable(x), as_variable(t)
    N = x.shape[0]
    
    p = softmax(x)
    p = clip(p, 1e-15, 1.0) # 防止出现log(0)
    log_p = log(p)
    tlog_p = log_p[np.arange(N), t.data] # 切片操作，取出正确类别编号的概率p
    y = -1 * sum(tlog_p) / N # 对于N个数据，计算每个数据的交叉熵误差，然后求平均
    return y

class SoftmaxCrossEntropy(Function):
    def forward(self, x, t):
        N = x.shape[0]
        log_z = utils.logsumexp(x, axis=1)
        log_p = x - log_z
        log_p = log_p[np.arange(N), t.ravel()]
        y = -log_p.sum() / np.float32(N)
        return y

    def backward(self, gy):
        x, t = self.inputs
        N, CLS_NUM = x.shape

        gy *= 1/N
        y = softmax(x)
        # convert to one-hot
        xp = cuda.get_array_module(t.data)
        t_onehot = xp.eye(CLS_NUM, dtype=t.dtype)[t.data]
        y = (y - t_onehot) * gy
        return y

def softmax_cross_entropy(x, t):
    return SoftmaxCrossEntropy()(x, t)


# 切片操作
class GetItem(Function):
    def __init__(self, slices):
        self.slices = slices

    def forward(self, x):
        y = x[self.slices]
        return y

    def backward(self, gy):
        x, = self.inputs
        f = GetItemGrad(self.slices, x.shape)
        return f(gy)


class GetItemGrad(Function):
    def __init__(self, slices, in_shape):
        self.slices = slices
        self.in_shape = in_shape

    def forward(self, gy):
        # gx = np.zeros(self.in_shape, dtype=gy.dtype)
        # np.add.at(gx, self.slices, gy)
        # return gx
        
        xp = cuda.get_array_module(gy)
        gx = xp.zeros(self.in_shape, dtype=gy.dtype)

        if xp is np:
            np.add.at(gx, self.slices, gy)
        else:
            xp.scatter_add(gx, self.slices, gy)
        return gx     

    def backward(self, ggx):
        return get_item(ggx, self.slices)


def get_item(x, slices):
    f = GetItem(slices)
    return f(x)


# clip(x, x_min, x_max): 限制输入的值在x_min和x_max之间，如果小于x_min就替换成x_min，如果大于x_max就替换成x_max
class Clip(Function):
    def __init__(self, x_min, x_max):
        self.x_min = x_min
        self.x_max = x_max

    def forward(self, x):
        # y = np.clip(x, self.x_min, self.x_max)
        xp = cuda.get_array_module(x)
        y = xp.clip(x, self.x_min, self.x_max)
        return y

    def backward(self, gy):
        x, = self.inputs
        mask = (x.data >= self.x_min) * (x.data <= self.x_max)
        gx = gy * mask
        return gx

def clip(x, x_min, x_max):
    return Clip(x_min, x_max)(x)


# 多分类问题的识别精度
# y: 神经网络的预测结果，ndarray或Variable类型
# t: 正确答案，ndarray或Variable类型
# 函数内部的计算是基于ndarray的，因为不能对该函数进行求导
def accuracy(y, t):
    y, t = as_variable(y), as_variable(t)
    
    pred = y.data.argmax(axis=1).reshape(t.shape)
    result = (pred == t.data)
    acc = result.mean()
    return Variable(as_array(acc))


# Inverted Dropout
# 训练过程中，随机让一部分神经元失活（输出为0），从而防止过拟合
# x: ndarray或Variable类型
def dropout(x, dropout_ratio=0.5):
    x = as_variable(x)
    
    if Config.train:
        xp = cuda.get_array_module(x)
        mask = xp.random.rand(*x.shape) > dropout_ratio # 让dropout_ratio比例的神经元失活
        scale = xp.array(1.0 - dropout_ratio).astype(x.dtype) # 只有（1 - dropout_ratio）的神经元参与计算，为了使训练和测试时的输出分布一致，需要scale来修正输出值
        y = x * mask / scale
        return y
    else:
        return x



# 从其他文件导入函数，这样用户就可以从functions.py导入所有的函数
from dezero.functions_conv import conv2d
from dezero.functions_conv import deconv2d
from dezero.functions_conv import conv2d_simple
from dezero.functions_conv import im2col
from dezero.functions_conv import col2im
from dezero.functions_conv import pooling_simple
from dezero.functions_conv import pooling
from dezero.functions_conv import average_pooling
from dezero.core import add
from dezero.core import sub
from dezero.core import rsub
from dezero.core import mul
from dezero.core import div
from dezero.core import neg
from dezero.core import pow
