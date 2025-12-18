# __init__.py是导入包时执行的第一个文件

# core_simple只支持计算一阶导数，core支持计算高阶导数
# is_simple_core = True
is_simple_core = False

if is_simple_core:
    # 使用户可以直接使用dezero中的类，如：from dezero import Variable
    from dezero.core_simple import Variable
    from dezero.core_simple import Function
    from dezero.core_simple import using_config
    from dezero.core_simple import no_grad
    from dezero.core_simple import as_array
    from dezero.core_simple import as_variable
    from dezero.core_simple import setup_variable
else:
    from dezero.core import Variable
    from dezero.core import Function
    from dezero.core import Config
    from dezero.core import using_config
    from dezero.core import no_grad
    from dezero.core import test_mode
    from dezero.core import as_array
    from dezero.core import as_variable
    from dezero.core import setup_variable
    from dezero.core import Parameter
    from dezero.layers import Layer
    from dezero.models import Model
    from dezero.dataloaders import DataLoader
    from . import functions
    from . import datasets
    from . import dataloaders
    from . import transforms

setup_variable()