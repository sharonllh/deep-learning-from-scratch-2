import contextlib
import weakref
import numpy as np
import dezero

# 导入cupy，支持在GPU上计算
try:
    import cupy
    array_types = (np.ndarray, cupy.ndarray)
except ImportError:
    array_types = (np.ndarray)


class Config:
    # 是否启用反向传播模式，神经网络的训练阶段需要反向传播，而推理阶段不需要
    enable_backprop = True
    
    # 训练模式还是测试模式
    train = True

# yield之前为预处理，之后为后处理
# 使用with using_config时，先执行预处理，再执行with作用域内的语句，最后执行后处理（即使发生异常也会处理）
@contextlib.contextmanager
def using_config(name, value):
    old_value = getattr(Config, name)
    setattr(Config, name, value)
    try:
        yield
    finally:
        setattr(Config, name, old_value)

def no_grad():
    return using_config("enable_backprop", False)

def test_mode():
    return using_config('train', False)

# 支持计算高阶导数的Variable类
# 基本思路：二阶导数为一阶导数的导数，因此对一阶导数的计算过程进行反向传播就能计算出二阶导数，
#          以此类推，对二阶导数的计算过程进行反向传播就能计算出三阶导数
# 与core_simple对比：grad是一个Variable而不是ndarray，因此在反向传播时可以构建一阶导数的计算图
class Variable:
    # 使Variable的运算符优先级高于ndarray，这样即使左操作数是ndarray，也会调用Variable中对应的方法（__radd__和__rmul__等）
    __array_priority__ = 200

    # data: 实际数据，为ndarray类型
    # name: 变量名称，为字符串类型
    def __init__(self, data, name=None):
        if data is not None:
            # if not isinstance(data, np.ndarray):
            if not isinstance(data, array_types):
                raise TypeError("{} is not supported".format(type(data)))

        self.data = data
        self.name = name
        self.grad = None # 反向传播时的导数
        self.creator = None # 创建变量的函数
        self.generation = 0 # 变量属于哪一代
    
    def set_creator(self, func):
        self.creator = func
        self.generation = func.generation + 1
    
    def clear_grad(self):
        self.grad = None
 
    # 形状
    # 使用@property来定义实例变量，调用方式为: x.shape
    @property
    def shape(self):
        return self.data.shape
    
    # 维度
    @property
    def ndim(self):
        return self.data.ndim
    
    # 元素个数
    @property
    def size(self):
        return self.data.size
    
    # 数据类型
    @property
    def dtype(self):
        return self.data.dtype
    
    # 第一个维度的元素个数
    # len(x)会调用x的__len__方法
    def __len__(self):
        return len(self.data)

    # 重写__repr__方法来自定义print输出的字符串
    # __repr__ VS. __str__：前者是给开发者看的，后者是给用户看的
    # print(x)会调用x的__str__方法，如果不存在就调用x的__repr__方法
    def __repr__(self):
        if self.data is None:
            return 'variable(None)'
        else:
            p = str(self.data).replace('\n', '\n' + ' ' * 9)
            return 'variable(' + p + ')'
    
    # # 重载乘法运算符*
    # # 使用*进行计算时，会先调用左操作数的__mul__方法，没有就再调用右操作数的__rmul__方法
    # def __mul__(self, other):
    #     return mul(self, other)
    
    # # 重载加法运算符+
    # def __add__(self, other):
    #     return add(self, other)
    
    # 改变张量的形状，用法类似numpy中的reshape函数：
    # y = x.reshape((2, 3)) # 传递元组
    # y = x.reshape([2, 3]) # 传递列表
    # y = x.reshape(2, 3) # 直接传递参数
    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)): # 当参数为元组或列表时，需要处理一下
            shape = shape[0]
        return dezero.functions.reshape(self, shape)
    
    # # 矩阵转置
    # def transpose(self):
    #     return dezero.functions.transpose(self)
    
    def transpose(self, *axes):
        if len(axes) == 0:
            axes = None
        elif len(axes) == 1:
            if isinstance(axes[0], (tuple, list)) or axes[0] is None:
                axes = axes[0]
        return dezero.functions.transpose(self, axes)
    
    @property
    def T(self):
        return dezero.functions.transpose(self)
    
    def sum(self, axis=None, keepdims=False):
        return dezero.functions.sum(self, axis, keepdims)
    
    # 将数据移动到CPU
    def to_cpu(self):
        if self.data is not None:
            self.data = dezero.cuda.as_numpy(self.data)
    
    # 将数据移动到GPU
    def to_gpu(self):
        if self.data is not None:
            self.data = dezero.cuda.as_cupy(self.data)
    
    # 切断当前变量与创造者的连接
    def unchain(self):
        self.creator = None
        
    # 从当前变量开始切断连接
    def unchain_backward(self):
        if self.creator is not None:
            funcs = [self.creator]
            while funcs:
                f = funcs.pop()
                for x in f.inputs:
                    if x.creator is not None:
                        funcs.append(x.creator)
                        x.unchain()
                    

    # 从当前变量开始反向传播，用循环实现
    # retain_grad: 是否保留中间变量（除输入变量以外的变量）的导数
    # create_graph: 是否创建一阶导数的计算图
    def backward(self, retain_grad=False, create_graph=False):
        # 自动生成导数，形状和数据类型与self.data相同，值为1
        if self.grad is None:
            # self.grad = np.ones_like(self.data)
            # self.grad = Variable(np.ones_like(self.data))
            xp = dezero.cuda.get_array_module(self.data)
            self.grad = Variable(xp.ones_like(self.data))
        
        funcs = []
        seen_set = set() # 防止函数被重复添加到funcs中

        # 在方法内部定义另一个方法：1. 只在父方法中使用 2. 使用父方法中定义的变量
        # 这个方法保证funcs中函数是根据辈分从小到大排序的，这样每次都会取出辈分最大的函数进行反向传播，从而保证复杂计算图中反向传播能正确进行
        def add_func(f):
            if f not in seen_set:
                funcs.append(f)
                funcs.sort(key=lambda func: func.generation) # 根据函数的辈分从小到大排序
                seen_set.add(f)

        add_func(self.creator)

        while funcs:
            f = funcs.pop() # pop方法：获取列表末尾的元素，并从列表中删除
            #gys = [output.grad for output in f.outputs]
            gys = [output().grad for output in f.outputs] # output为弱引用
            
            with using_config('enable_backprop', create_graph): # 判断在反向传播时是否构造计算图
                gxs = f.backward(*gys) # 使用*解包列表
                if not isinstance(gxs, tuple):
                    gxs = (gxs,)
                
                for x, gx in zip(f.inputs, gxs):
                    if x.grad is None:
                        x.grad = gx
                    else:
                        # 当重复使用一个变量时（如y = x + x），导数需要求和
                        # 并且此处不能用+=，否则会直接覆盖x.grad所在内存的数据，导致错误
                        # x.grad += gx
                        x.grad = x.grad + gx

                    # 把前一个变量的创造者加到列表中，从而继续执行
                    if x.creator is not None:
                        add_func(x.creator)
            
            # 重置中间变量的导数，从而使导数的引用计数变为0，从内存中被删除
            # 中间变量是由各个函数构造的，输入变量不是由函数构造的
            if not retain_grad:
                for output in f.outputs:
                    output().grad = None


# 支持计算高阶导数的Function类
# 与core_simple对比：backward方法的输入和输出都是Variable而不是ndarray，因此在反向传播时可以构造一阶导数的计算图
class Function:
    # 前向传播
    # inputs: 输入变量，为Variable或ndarray类型的列表（如果是ndarray类型，在方法中会被转成Variable类型）
    #         *表示可变长参数，调用时直接传入多个参数，而不需要构造列表
    # 返回值：输出变量，如果只有一个元素，返回Variable类型，否则返回Variable类型的列表
    def __call__(self, *inputs):
        inputs = [as_variable(input) for input in inputs]
        xs = [input.data for input in inputs]
        ys = self.forward(*xs) # 使用*解包列表
        if not isinstance(ys, tuple):
            ys = (ys,)
        outputs = [Variable(as_array(y)) for y in ys]

        # 不需要反向传播时，应避免不必要的引用，从而使对象能及时从内存中删除
        if Config.enable_backprop:
            # 设置函数属于哪一代，取输入变量的最大辈分
            self.generation = max([input.generation for input in inputs])

            # 建立变量和函数的连接
            for output in outputs:
                output.set_creator(self)
            self.inputs = inputs
            #self.outputs = outputs
            self.outputs = [weakref.ref(output) for output in outputs] # 使用弱引用，避免函数和输出变量之间的循环引用，这样当它们的引用计数为0时，就会从内存中删除

        return outputs if len(outputs) > 1 else outputs[0]

    # 前向传播
    # xs: ndarray类型的列表
    # 返回值：ndarray类型的列表
    def forward(self, xs):
        raise NotImplementedError()
    
    # 反向传播
    # gys: 从输出传播来的导数，为Variable类型的列表
    # 返回值：关于输入变量的导数，为Variable类型的列表
    def backward(self, gys):
        raise NotImplementedError()

# 用0维的ndarray进行计算，得到的结果并不是ndarray，此时需要把结果转换成ndarray
# 例如：y = np.array(1.0) ** 2，y的类型为float64，而不是ndarray
# 添加array_module参数用于支持GPU上计算
def as_array(x, array_module=np):
    if np.isscalar(x):
        return array_module.array(x)
    return x

# 把ndarray转换成Variable，这样就能使Variable与ndarray一起运算了
# 例如：Variable(np.array(1.0)) * np.array(2.0)
def as_variable(obj):
    if isinstance(obj, Variable):
        return obj
    else:
        return Variable(obj)

# 加法函数
class Add(Function):
    # 前向传播：y = x0 + x1
    def forward(self, x0, x1):
        # numpy运算支持广播，如：x0 = np.array([1, 2, 3]), x1 = np.array([10]), y = x0 + x1
        # 在上述计算时，会在背后进行广播，使x0和x1的形状相匹配，得到y = np.array([11, 12, 13])
        # 正向传播时会自动进行广播，因为代码是基于ndarray的
        self.x0_shape, self.x1_shape = x0.shape, x1.shape
        
        y = x0 + x1
        return y
    
    # 反向传播：dy/dx0 = 1, dy/dx1 = 1
    def backward(self, gy):
        gx0, gx1 = gy, gy
        
        # 如果正向传播时进行了广播，反向传播就要恢复梯度gx0和gx1的形状，与原来的x0和x1一致
        if self.x0_shape != self.x1_shape:
            gx0 = dezero.functions.sum_to(gx0, self.x0_shape)
            gx1 = dezero.functions.sum_to(gx1, self.x1_shape)
        
        return gx0, gx1

def add(x0, x1):
    # 使Variable能与int、float等类型一起运算，例如：Variable(np.array(1.0)) * 2.0
    # 传入as_array的第二个参数用于支持在GPU上计算
    x1 = as_array(x1, dezero.cuda.get_array_module(x0.data))
     
    return Add()(x0, x1)

# 乘法函数
class Mul(Function):
    # 前向传播：y = x0 * x1
    def forward(self, x0, x1):
        self.x0_shape, self.x1_shape = x0.shape, x1.shape        
        y = x0 * x1
        return y
    
    # 后向传播：dy/dx0 = x1, dy/dx1 = x0
    def backward(self, gy):
        # x0, x1 = self.inputs[0].data, self.inputs[1].data
        
        x0, x1 = self.inputs
        gx0, gx1 = gy * x1, gy * x0
                
        if self.x0_shape != self.x1_shape:
            gx0 = dezero.functions.sum_to(gx0, self.x0_shape)
            gx1 = dezero.functions.sum_to(gx1, self.x1_shape)
        
        return gx0, gx1

def mul(x0, x1):
    x1 = as_array(x1, dezero.cuda.get_array_module(x0.data))
    return Mul()(x0, x1)

# 相反数
class Neg(Function):
    # 前向传播：y = -x
    def forward(self, x):
        return -x

    # 反向传播：dy/dx = -1
    def backward(self, gy):
        return -gy

def neg(x):
    return Neg()(x)

# 减法函数
class Sub(Function):
    # 前向传播：y = x0 - x1
    def forward(self, x0, x1):
        self.x0_shape, self.x1_shape = x0.shape, x1.shape    
        y = x0 - x1
        return y
    
    # 后向传播：dy/dx0 = 1, dy/dx1 = -1
    def backward(self, gy):
        gx0, gx1 = gy, -gy
        
        if self.x0_shape != self.x1_shape:
            gx0 = dezero.functions.sum_to(gx0, self.x0_shape)
            gx1 = dezero.functions.sum_to(gx1, self.x1_shape)
        
        return gx0, gx1
    
def sub(x0, x1):
    x1 = as_array(x1, dezero.cuda.get_array_module(x0.data))
    return Sub()(x0, x1)

def rsub(x0, x1):
    x1 = as_array(x1, dezero.cuda.get_array_module(x0.data))
    return Sub()(x1, x0)

# 除法函数
class Div(Function):
    # 前向传播：y = x0 / x1
    def forward(self, x0, x1):
        self.x0_shape, self.x1_shape = x0.shape, x1.shape
        y = x0 / x1
        return y
    
    # 反向传播：dy/dx0 = 1 / x1, dy/dx1 = -x0 / x1^2
    def backward(self, gy):
        # x0, x1 = self.inputs[0].data, self.inputs[1].data
        x0, x1 = self.inputs
        gx0 = gy / x1
        gx1 = gy * (-x0 / x1 ** 2)
        
        if self.x0_shape != self.x1_shape:
            gx0 = dezero.functions.sum_to(gx0, self.x0_shape)
            gx1 = dezero.functions.sum_to(gx1, self.x1_shape)
        
        return gx0, gx1

def div(x0, x1):
    x1 = as_array(x1, dezero.cuda.get_array_module(x0.data))
    return Div()(x0, x1)

def rdiv(x0, x1):
    x1 = as_array(x1, dezero.cuda.get_array_module(x0.data))
    return div(x1, x0)

# 幂运算
class Pow(Function):
    # c: 指数
    def __init__(self, c):
        self.c = c

    # 前向传播：y = x^c
    def forward(self, x,):
        y = x ** self.c
        return y
    
    # 反向传播：dy/dx = c * x^(c-1)
    def backward(self, gy):
        # x = self.inputs[0].data
        x = self.inputs[0]
        c = self.c
        gx = gy * c * x ** (c - 1)
        return gx

def pow(x, c):
    return Pow(c)(x)

# 实现Variable的运算符重载，与在Variable类中实现__mul__和__add__等方法的结果一样
# 这个方法会在__init__.py中被调用
def setup_variable():
    Variable.__mul__ = mul
    Variable.__rmul__ = mul # Variable对象为右操作数
    Variable.__add__ = add
    Variable.__radd__ = add
    Variable.__neg__ = neg
    Variable.__sub__ = sub
    Variable.__rsub__ = rsub
    Variable.__truediv__ = div
    Variable.__rtruediv__ = rdiv
    Variable.__pow__ = pow
    Variable.__getitem__ = dezero.functions.get_item # 切片操作


# 神经网络的参数
# 这个类与Variable类的功能完全相同，但是可以用isinstance()来区分Variable和Parameter实例，从而只收集Parameter实例
class Parameter(Variable):
    pass