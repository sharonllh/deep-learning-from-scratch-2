import math
import random
import numpy as np
from dezero import cuda


# 从给定数据集中取出小批量的数据
# 该类可以作为Python的迭代器使用（实现了特殊方法__iter__和__next__）
class DataLoader:
    # dataset: 为Dataset类型
    # batch_size: 小批量数据的大小
    # shuffle: 在每轮训练时，是否对数据集进行随机重排
    # gpu: 是否在GPU上计算
    def __init__(self, dataset, batch_size, shuffle=True, gpu=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.gpu = gpu
        
        self.data_size = len(dataset)
        self.max_iter = math.ceil(self.data_size / self.batch_size)
        
        self.reset()
        
    def reset(self):
        self.iteration = 0
        if self.shuffle:
            self.index = np.random.permutation(self.data_size) # 对数据集的索引进行随机重排
        else:
            self.index = np.arange(self.data_size)
    
    def __iter__(self):
        return self
    
    def __next__(self):
        if self.iteration >= self.max_iter:
            self.reset()
            raise StopIteration # 终止迭代，但不会终止程序执行
        
        i, batch_size = self.iteration, self.batch_size
        batch_index = self.index[i*batch_size : (i+1)*batch_size]
        batch = [self.dataset[idx] for idx in batch_index]
        # x = np.array([example[0] for example in batch])
        # t = np.array([example[1] for example in batch])
        
        xp = cuda.cupy if self.gpu else np
        x = xp.array([example[0] for example in batch])
        t = xp.array([example[1] for example in batch])
        
        self.iteration += 1
        return x, t
    
    def next(self):
        return self.__next__()
    
    # 在CPU上计算
    def to_cpu(self):
        self.gpu = False
    
    # 在GPU上计算
    def to_gpu(self):
        self.gpu = True


# 用于时间序列数据的数据加载器
class SeqDataLoader(DataLoader):
    def __init__(self, dataset, batch_size, gpu=False):
        super().__init__(dataset=dataset, batch_size=batch_size, shuffle=False, gpu=gpu)
    
    def __next__(self):
        if self.iteration >= self.max_iter:
            self.reset()
            raise StopIteration
        
        # 假设有1000个数据，batch size为2，那么第1个样本数据从0开始取，第2个样本数据从500开始取
        jump = self.data_size // self.batch_size
        batch_index = [(i*jump + self.iteration) % self.data_size for i in range(self.batch_size)]
        batch = [self.dataset[i] for i in batch_index]
        
        xp = cuda.cupy if self.gpu else np
        x = xp.array([example[0] for example in batch])
        t = xp.array([example[1] for example in batch])
        
        self.iteration += 1
        return x, t