import unittest
import numpy as np
from dezero import Variable # core_simple

# 测试dezero.core_simple的Variable类
class VariableTest(unittest.TestCase):
    def test_data_valiation(self):
        try:
            x = Variable(np.array(1.0))
        except Exception as e:
            self.fail(f"Unexpected exception raised: {e}")

        try:
            x = Variable(None)
        except Exception as e:
            self.fail(f"Unexpected exception raised: {e}")
        
        with self.assertRaises(TypeError):
            x = Variable(1.0) # 抛出异常

    def test_properties(self):
        x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
        self.assertEqual(x.shape, (2, 3))
        self.assertEqual(x.ndim, 2)
        self.assertEqual(x.size, 6)
        self.assertEqual(x.dtype, 'int64')

    def test_len(self):
        x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
        y = len(x)
        self.assertEqual(y, 2)

    def test_repr(self):
        x = Variable(None)
        y = repr(x)
        self.assertEqual(y, 'variable(None)')

        x = Variable(np.array(1.0))
        y = repr(x)
        self.assertEqual(y, 'variable(1.0)')

        x = Variable(np.array([1, 2, 3]))
        y = repr(x)
        self.assertEqual(y, 'variable([1 2 3])')

        x = Variable(np.array([[1, 2, 3], [4, 5, 6]]))
        y = repr(x)
        expected = '''variable([[1 2 3]
          [4 5 6]])'''
        self.assertEqual(y, expected)

    def test_operator_overloading(self):
        a = Variable(np.array(3.0))
        b = Variable(np.array(2.0))
        c = Variable(np.array(1.0))
        y = a * b + c
        y.backward()
        self.assertEqual(y.data, 7.0)
        self.assertEqual(a.grad, 2.0)
        self.assertEqual(b.grad, 3.0)
        self.assertEqual(c.grad, 1.0)

        x = Variable(np.array(2.0))
        y = -x
        y.backward()
        self.assertEqual(y.data, -2.0)
        self.assertEqual(x.grad, -1.0)

        x = Variable(np.array(2.0))
        y = 2.0 - x
        y.backward()
        self.assertEqual(y.data, 0.0)
        self.assertEqual(x.grad, -1.0)

        x.clear_grad()
        y = x - 1.0
        y.backward()
        self.assertEqual(y.data, 1.0)
        self.assertEqual(x.grad, 1.0)

        x = Variable(np.array(5.0))
        y = x / 2.0
        y.backward()
        self.assertEqual(y.data, 2.5)
        self.assertEqual(x.grad, 0.5)

        x.clear_grad()
        y = 10 / x
        y.backward()
        self.assertEqual(y.data, 2.0)
        self.assertEqual(x.grad, -0.4)

        x = Variable(np.array(2.0))
        y = x ** 3
        y.backward()
        self.assertEqual(y.data, 8.0)
        self.assertEqual(x.grad, 12.0)