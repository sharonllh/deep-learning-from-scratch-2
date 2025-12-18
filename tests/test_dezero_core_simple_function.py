import unittest
import weakref
import numpy as np
from dezero import Variable, no_grad # core_simple
from dezero.core_simple import Config
from dezero.core_simple import add
from dezero.core_simple import mul
from dezero.functions_simple import square

# 测试dezero.core_simple的Function类
class FunctionTest(unittest.TestCase):
    def test_add(self):
        x0 = Variable(np.array(2))
        x1 = Variable(np.array(3))
        y = add(x0, x1)

        self.assertIsInstance(y, Variable)
        self.assertEqual(y.data, 5)
    
    def test_mul(self):
        a = Variable(np.array(3.0))
        b = Variable(np.array(2.0))
        c = Variable(np.array(1.0))
        y = add(mul(a, b), c)
        y.backward()

        self.assertEqual(y.data, 7.0)
        self.assertEqual(a.grad, 2.0)
        self.assertEqual(b.grad, 3.0)

    def test_composite_method(self):
        x = Variable(np.array(2.0))
        y = Variable(np.array(3.0))
        z = add(square(x), square(y)) # z = x^2 + y^2
        z.backward()

        self.assertEqual(z.data, 13.0)        
        self.assertEqual(x.grad, 4.0)
        self.assertEqual(y.grad, 6.0)

    def test_repeated_use_of_variable(self):
        x = Variable(np.array(3.0))
        y = add(x, x)
        y.backward()        
        self.assertEqual(y.data, 6.0)
        self.assertEqual(x.grad, 2.0)

        x = Variable(np.array(3.0))
        y = add(add(x, x), x)
        y.backward()
        self.assertEqual(y.data, 9.0)
        self.assertEqual(x.grad, 3.0)

    def test_clear_grad(self):
        # 第一次使用x
        x = Variable(np.array(3.0))
        y = add(x, x)
        y.backward()
        self.assertEqual(y.data, 6.0)
        self.assertEqual(x.grad, 2.0)

        # 第二次使用x
        x.clear_grad() # 使用同一个x进行其他计算时，如果不调用该函数清除导数，x的导数会加到第一次使用的导数上
        y = add(add(x, x), x)
        y.backward()
        self.assertEqual(y.data, 9.0)
        self.assertEqual(x.grad, 3.0) # 不调用clear_grad -> 5.0，调用clear_grad -> 3.0

    def test_using_generation(self):
        x = Variable(np.array(2.0))
        a = square(x)
        y = add(square(a), square(a)) # y = (x^2)^2 + (x^2)^2 = 2x^4
        y.backward()

        self.assertEqual(y.data, 32.0)
        self.assertEqual(x.grad, 64.0) # dy/dx = 8x^3 = 64.0

    def test_weak_ref(self):
        a = np.array([1, 2, 3])
        b = weakref.ref(a) # 弱引用不增加引用计数

        # print(b) # <weakref at 0x000001ECEF0FAC50; to 'numpy.ndarray' at 0x000001ECEF0570F0>
        # print(b()) # [1 2 3]
        self.assertEqual(id(b()), id(a))

        a = None
        # print(b) # <weakref at 0x000001ECEF0FAC50; dead>
        # print(b()) # None
        self.assertEqual(id(b()), id(a))

    def test_not_retain_grad(self):
        x0 = Variable(np.array(1.0))
        x1 = Variable(np.array(1.0))
        t = add(x0, x1)
        y = add(x0, t)
        y.backward()

        self.assertEqual(x0.grad, 2.0)
        self.assertEqual(x1.grad, 1.0)
        self.assertIsNone(t.grad)
        self.assertIsNone(y.grad)

    def test_not_enable_backprop(self):
        self.assertTrue(Config.enable_backprop)
        with no_grad():
            self.assertFalse(Config.enable_backprop)
            x = Variable(np.array(2.0))
            y = square(x)
            #y.backward() # 不可以调用backward方法，会报错
            self.assertFalse(Config.enable_backprop)
        self.assertTrue(Config.enable_backprop)

    def test_calculate_variable_with_ndarray(self):
        x = Variable(np.array(2.0))
        y = x * np.array(3.0)
        y.backward()
        self.assertEqual(y.data, 6.0)
        self.assertEqual(x.grad, 3.0)

        x.clear_grad()
        y = np.array(5.0) + x
        y.backward()
        self.assertEqual(y.data, 7.0)
        self.assertEqual(x.grad, 1.0)

    def test_calculate_variable_with_numeric_type(self):
        x = Variable(np.array(2.0))
        y = 3.0 * x + 1.0
        y.backward()
        self.assertEqual(y.data, 7.0)
        self.assertEqual(x.grad, 3.0)