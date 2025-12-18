# 测试dezero.dataloaders中的SeqDataLoader

import _setup_path
import dezero # core

train_set = dezero.datasets.SinCurve(train=True)
dataloader = dezero.dataloaders.SeqDataLoader(train_set, batch_size=3)

x, t = next(dataloader)
print(x)
print(t)
# [[-0.04574161]
#  [ 0.91529914]
#  [-0.84781583]]
# [[ 0.05088019]
#  [ 0.82998081]
#  [-0.8909453 ]]

print('---')
x, t = next(dataloader)
print(x)
print(t)
# [[ 0.05088019]
#  [ 0.82998081]
#  [-0.8909453 ]]
# [[ 0.01070456]
#  [ 0.82131894]
#  [-0.89738755]]