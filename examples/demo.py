"""pdtoolkit 使用示例.

运行: python examples/demo.py
"""

import pandas as pd

from pdtoolkit import cleaning, grouping, pivot, timeseries, utils

pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 120)


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main() -> None:
    # 0. 生成演示数据(内置脏值:缺失、重复、空格)
    raw = utils.generate_sales_data(n=200, seed=42)
    section("0. 原始数据概览")
    print(f"形状: {raw.shape}")
    print(raw.head(3))

    # 1. 表格清洗
    section("1. 表格清洗 quick_clean")
    clean, report = cleaning.quick_clean(raw)
    print("清洗报告:", report)
    print(clean.head(3))
    clean = timeseries.to_datetime_safe(clean, "date")

    # 2. 透视
    section("2. 透视:各地区各产品销售额")
    pt = pivot.pivot_report(clean, index="region", columns="product", values="sales")
    print(pt.round(0))
    print("\n交叉表占比(%):")
    print(pivot.crosstab_pct(clean, row="region", col="product"))

    # 3. 分组
    section("3. 分组聚合:各地区指标")
    print(grouping.group_agg(clean, by="region", aggs={"sales": ["sum", "mean"], "quantity": "max"}))
    print("\n各地区销售额 Top2 产品:")
    print(grouping.group_topn(clean, by="region", value_col="sales", n=2).head(6))
    print("\n组内占比:")
    print(grouping.group_share(clean, by="region", value_col="sales").head(4))

    # 4. 时间序列
    section("4. 时间序列:按周重采样 + 滚动均值")
    weekly = timeseries.resample(clean, time_col="date", freq="W", aggs={"sales": "sum", "quantity": "sum"})
    weekly = timeseries.add_rolling(weekly, "sales", windows=[4], stats=["mean"])
    print(weekly.tail(6).round(0))
    print("\n时间特征:")
    print(timeseries.add_time_features(clean.head(3), "date", ["year", "month", "dayofweek", "is_weekend"]))

    section("完成 ✓")


if __name__ == "__main__":
    main()
