# 测试dezero.dataloaders中的DataLoader类

import _setup_path
import numpy as np
from dezero import DataLoader
from dezero.datasets import Spiral

batch_size = 10
max_epoch = 1

train_set = Spiral(train=True)
test_set = Spiral(train=False)

train_loader = DataLoader(train_set, batch_size, shuffle=True)
test_loader = DataLoader(test_set, batch_size, shuffle=False)

for epoch in range(max_epoch):
    for x, t in train_loader: # 将Dataloader作为迭代器调用
        print(x.shape, t.shape) # (10, 2) (10,)
        break
    
    for x, t in test_loader:
        print(x.shape, t.shape) # (10, 2) (10,)
        break