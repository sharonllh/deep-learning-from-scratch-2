# 了解ndarray的保存和加载

import _setup_path
import numpy as np

print('-----单个ndarray的保存和加载-----')
file_name = 'test_scripts/test.npy'
x = np.array([1, 2, 3])
np.save(file_name, x)

xx = np.load(file_name)
print(xx) # [1 2 3]

print('-----多个ndarray的保存和加载-----')
file_name = 'test_scripts/test.npz'
x1 = np.array([1, 2, 3])
x2 = np.array([4, 5, 6])

# np.savez(file_name, x1=x1, x2=x2)
data = {'x1':x1, 'x2':x2}
# np.savez(file_name, **data) # **用于解构字典
np.savez_compressed(file_name, **data) # 压缩并保存

arrays = np.load(file_name)
xx1 = arrays['x1']
xx2 = arrays['x2']
print(xx1) # [1 2 3]
print(xx2) # [4 5 6]