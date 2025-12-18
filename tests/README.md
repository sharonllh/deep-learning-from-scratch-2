本目录包含项目中所有的单元测试，运行方式如下：

1. 运行单个测试文件
    ```
    python -m unittest tests\XXX.py
    ```

2. 运行所有测试文件（以`test*.py`命名）
    ```
    python -m unittest discover tests
    ```