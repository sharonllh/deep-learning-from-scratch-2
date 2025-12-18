if '__file__' in globals():
    import os, sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '../test_scripts'))

import unittest
import numpy as np
from dezero import Variable # core_simple
from dezero.functions_simple import square
from test_scripts.calculate_numerical_diff import numerical_diff

# 测试dezero.functions_simple中的square函数
class SquareTest(unittest.TestCase):
    def test_forward(self):
        x = Variable(np.array(2.0))
        y = square(x)
        expected = np.array(4.0)
        self.assertEqual(y.data, expected)

    def test_backward(self):
        x = Variable(np.array(3.0))
        y = square(x)
        y.backward()
        expected = np.array(6.0)
        self.assertEqual(x.grad, expected)

    def test_gradient_check(self):
        x = Variable(np.random.rand(1)) # 生成一个随机数作为输入
        y = square(x)
        y.backward()
        num_grad = numerical_diff(square, x)
        flg = np.allclose(x.grad, num_grad) # np.allclose方法: 判断两个ndarray是否近似相等
        self.assertTrue(flg)


# 运行单元测试
# 如果不加这一行，就需要在命令行执行：python -m unittest test_square.py   
#unittest.main()