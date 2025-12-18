# 以python命令的形式（如python test_scripts\numerical_diff.py）运行代码时，变量__file__会被定义为全局变量
# 此时，获取当前文件的路径，并将其父目录添加到模块的搜索路径中
if '__file__' in globals():
    import os, sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))