"""工具函数模块,供各清洗/分析模块内部复用。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _check_frame(df: object) -> None:
    """校验输入是否为 DataFrame。"""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"需要一个 pandas.DataFrame,收到 {type(df).__name__}")


def _resolve_columns(df: pd.DataFrame, columns: list[str] | None) -> list[str]:
    """解析列选择;为 None 时返回全部列,否则校验列是否存在。"""
    if columns is None:
        return list(df.columns)
    if isinstance(columns, str):
        columns = [columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"列不存在: {missing}。可用列: {list(df.columns)}")
    return list(columns)


def generate_sales_data(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """生成一份带脏值的模拟销售数据,便于演示与测试。

    包含列:order_id, date, region, product, sales, quantity, discount。
    其中混入少量重复行、缺失值和前后空格,方便演示清洗流程。
    """
    rng = np.random.default_rng(seed)
    regions = ["华东", "华南", "华北", "西南"]
    products = ["Widget-A", "Widget-B", "Gadget-C", "Gadget-D"]
    dates = pd.date_range("2024-01-01", periods=90, freq="D")
    df = pd.DataFrame(
        {
            "order_id": [f"OD{1000 + i}" for i in range(n)],
            "date": rng.choice(dates, size=n),
            "region": rng.choice(regions, size=n),
            "product": rng.choice(products, size=n),
            "sales": rng.normal(500, 150, size=n).round(2),
            "quantity": rng.integers(1, 20, size=n),
            "discount": rng.uniform(0, 0.3, size=n).round(2),
        }
    )
    # 注入脏数据
    df.loc[5, "sales"] = np.nan
    df.loc[9, "region"] = "  华东 "
    df.loc[12, "product"] = None
    df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)  # 两条重复
    return df
