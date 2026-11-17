"""pdtoolkit - 实用的 pandas 数据处理工具箱.

四大核心能力:
    - cleaning   : 表格清洗(列名规范化、缺失值、去重、异常值、类型修复)
    - pivot      : 数据透视(透视表、交叉表、长宽表转换、带合计透视)
    - grouping   : 分组聚合(聚合、组内 TopN、组内占比、累计、描述统计)
    - timeseries : 时间序列(时间解析、重采样、滚动、滞后、时间特征、补缺)

设计原则:
    - 不修改原始 DataFrame,始终返回新对象
    - 参数校验清晰,报错信息友好
    - 函数职责单一,可自由组合
"""

__version__ = "0.1.0"
__author__ = "alston-peng"

from . import cleaning, grouping, pivot, timeseries, utils

__all__ = ["cleaning", "pivot", "grouping", "timeseries", "utils", "__version__"]
