# 项目简介

阅读《深度学习入门2：自制框架》时，实现的代码。

官方示例代码：[https://www.ituring.com.cn/book/2863](https://www.ituring.com.cn/book/2863)

# 环境配置

1. 参考[deep-learning-from-scratch](https://github.com/sharonllh/deep-learning-from-scratch)项目的`环境配置`，把虚拟环境名`DeepLearningFromScratch`替换成`DeepLearningFromScratch2`。

2. 安装[Graphviz工具集](https://graphviz.org/download/)，并把`bin`目录添加到环境变量中。

# 目录结构

| 目录 | 详细说明 |
| --- | --- |
| .vscode | VS Code配置文件，用于设置默认终端为`Anaconda Prompt`，且激活`DeepLearningFromScratch2`虚拟环境 |
| dezero | 自制框架的代码 |
| graphviz_samples | `Graphviz`的使用示例 |
| test_scripts | 测试dezero的脚本文件 |
| tests | 测试dezero的单元测试 |
| environment.yml | Anaconda配置文件，用于管理依赖 |