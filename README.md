# pdtoolkit

> 实用的 pandas 数据处理工具箱 —— 表格清洗 · 透视 · 分组 · 时间序列

一个轻量的 pandas 辅助库,把数据分析中最常用的操作封装成简单、可组合的函数。所有函数都不修改原始 DataFrame,始终返回新对象。

> 本项目为数据科学项目打卡清单「前置基础工具栈 · pandas」打卡作品。

## 功能概览

| 模块 | 说明 | 主要函数 |
|------|------|----------|
| `cleaning` | 表格清洗 | `quick_clean` `normalize_columns` `handle_missing` `remove_duplicates` `clean_strings` `fix_dtypes` `cap_outliers` `drop_empty` |
| `pivot` | 数据透视 | `pivot_report` `crosstab_pct` `to_long` `pivot_with_totals` `topn_pivot` |
| `grouping` | 分组聚合 | `group_agg` `group_topn` `group_share` `group_cumulative` `group_summary` |
| `timeseries` | 时间序列 | `to_datetime_safe` `resample` `add_rolling` `add_lag` `add_diff` `add_time_features` `fill_time_gaps` |
| `utils` | 辅助工具 | `generate_sales_data` |

## 安装

```bash
pip install -e .          # 可编辑安装(开发用)
pip install -e ".[dev]"   # 含 pytest
```

依赖:`pandas >= 2.0`、`numpy >= 1.24`。

## 快速开始

```python
from pdtoolkit import cleaning, pivot, grouping, timeseries, utils

# 生成一份演示数据(自带缺失值、重复、脏字符串)
df = utils.generate_sales_data(n=200)

# 1. 一键清洗,返回 (表格, 报告)
clean, report = cleaning.quick_clean(df)
print(report)  # {'rows_before': ..., 'missing_after': 0, ...}

# 2. 透视:各地区 × 各产品的销售额
pt = pivot.pivot_report(clean, index="region", columns="product", values="sales")

# 3. 分组:各地区销售额总和与均值
agg = grouping.group_agg(clean, by="region", aggs={"sales": ["sum", "mean"]})

# 4. 时间序列:按周重采样 + 4 周滚动均值
clean = timeseries.to_datetime_safe(clean, "date")
weekly = timeseries.resample(clean, "date", freq="W", aggs={"sales": "sum"})
weekly = timeseries.add_rolling(weekly, "sales", windows=[4], stats=["mean"])
```

完整示例见 [`examples/demo.py`](examples/demo.py),运行:

```bash
python examples/demo.py
```

## API 速览

### 表格清洗 `cleaning`

- `normalize_columns(df)` —— 列名去空格、转小写、特殊字符转下划线,自动处理重名。
- `handle_missing(df, strategy='auto', columns=None, fill_value=None)` —— 支持 `auto/drop/mean/median/mode/ffill/bfill/constant`。
- `remove_duplicates(df, subset=None, keep='first')` —— 去重并重置索引。
- `clean_strings(df, columns=None)` —— 去首尾空格、压缩空白、空串转 NaN。
- `fix_dtypes(df)` —— 自动把可转数字的列转为数值型,低基数列转 category。
- `cap_outliers(df, columns, method='iqr', factor=1.5)` —— IQR / Z-score 缩尾。
- `drop_empty(df, threshold=1.0, axis=1)` —— 删除缺失比例过高的行列。
- `quick_clean(df, ...)` —— 一键流水线,返回 `(df, report)`。

### 数据透视 `pivot`

- `pivot_report(df, index, columns, values, aggfunc='sum', margins=True)` —— 透视表。
- `crosstab_pct(df, row, col, normalize='all')` —— 交叉表百分比。
- `to_long(df, id_cols, value_cols=None)` —— 宽表转长表。
- `pivot_with_totals(...)` —— 带行列合计的透视表。
- `topn_pivot(df, index, columns, values, top_n=5)` —— 每组 TopN 透视。

### 分组聚合 `grouping`

- `group_agg(df, by, aggs)` —— 多指标聚合,列名自动扁平化。
- `group_topn(df, by, value_col, n=3)` —— 每组 TopN 行。
- `group_share(df, by, value_col)` —— 组内占比(百分比)。
- `group_cumulative(df, by, value_col, sort_by=None)` —— 组内累计。
- `group_summary(df, by, numeric_cols=None)` —— 分组描述统计。

### 时间序列 `timeseries`

- `to_datetime_safe(df, column)` —— 安全解析时间列。
- `resample(df, time_col, freq='D', aggs=None)` —— 按频率重采样聚合。
- `add_rolling(df, value_col, windows=[3,7], stats=['mean'])` —— 滚动统计。
- `add_lag(df, value_col, lags=[1,7])` —— 滞后特征。
- `add_diff(df, value_col, periods=1)` —— 差分特征。
- `add_time_features(df, time_col, features=None)` —— 提取年/月/日/星期/季度/周末等。
- `fill_time_gaps(df, time_col, freq='D', method='ffill')` —— 补齐缺失时间点。

## 测试

```bash
pytest tests/ -q
```

29 个单元测试覆盖四大模块的全部函数,基于 pandas 3.x 验证通过。

## 项目结构

```
pdtoolkit/
├── pdtoolkit/          # 核心包
│   ├── cleaning.py
│   ├── pivot.py
│   ├── grouping.py
│   ├── timeseries.py
│   └── utils.py
├── examples/demo.py    # 完整演示
├── tests/              # 单元测试
├── pyproject.toml
└── README.md
```

## License

闭源项目,保留所有权利。未经许可不得复制、修改或分发。
