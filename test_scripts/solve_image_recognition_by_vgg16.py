# 基于dezero，使用VGG16模型（已训练）进行图像识别

import _setup_path
import numpy as np
from dezero.models import VGG16
from dezero import utils
from dezero import test_mode
from dezero import datasets
from PIL import Image

# 创建VGG16模型（已训练）
model = VGG16(pretrained=True)

# 使用虚拟数据，绘制计算图
# x = np.random.randn(1, 3, 224, 224).astype(np.float32)
# model.plot(x, to_file='test_scripts/vgg16.png')

# 加载样本图像
url = 'https://github.com/oreilly-japan/deep-learning-from-scratch-3/raw/images/zebra.jpg'
img_path = utils.get_file(url) # 下载图像
img = Image.open(img_path) # 读取图像
# img.show() # 显示图像

# 将图像转换成ndarray
x = VGG16.preprocess(img)
print(type(x), x.shape) # <class 'numpy.ndarray'> (3, 224, 224)

# 增加一个维度
x = x[np.newaxis]
print(type(x), x.shape) # <class 'numpy.ndarray'> (1, 3, 224, 224)

# 图像识别
with test_mode():
    y = model(x)
    
predict_id = np.argmax(y.data)
print(predict_id) # 340

# 显示标签
labels = datasets.ImageNet.labels()
label = labels[predict_id]
print(label) # zebra

# 计算图的可视化
model.plot(x, to_file='test_scripts/vgg16.png')