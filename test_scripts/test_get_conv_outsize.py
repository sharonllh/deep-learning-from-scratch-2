# 测试dezero.utils中的get_conv_outsize函数

import _setup_path
import dezero.utils as utils


H, W = 4, 4 # 输入数据的大小（高和宽）
KH, KW = 3, 3 # 过滤器的大小
SH, SW = 1, 1 # 步幅的大小
PH, PW = 1, 1 # 填充的大小

# 计算输出的大小
OH = utils.get_conv_outsize(H, KH, SH, PH)
OW = utils.get_conv_outsize(W, KW, SW, PW)
print(OH, OW) # 4 4