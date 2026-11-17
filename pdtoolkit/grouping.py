"""分组聚合模块.

封装 groupby 的高频用法:多指标聚合、组内 TopN、组内占比、组内累计、分组描述统计。
"""

from __future__ import annotations

import pandas as pd

from .utils import _check_frame, _resolve_columns


def group_agg(
    df: pd.DataFrame,
    by: str | list[str],
    aggs: dict[str, str | list[str]],
) -> pd.DataFrame:
    """多指标分组聚合.

    参数
    ----
    by : 分组列。
    aggs : {'销售额': ['sum', 'mean'], '数量': 'max'} 形式的聚合字典。
    返回扁平化列名的结果表(如 ``销售额_sum``)。
    """
    _check_frame(df)
    by_list = [by] if isinstance(by, str) else list(by)
    _resolve_columns(df, by_list)
    _resolve_columns(df, list(aggs.keys()))
    result = df.groupby(by_list, as_index=False).agg(aggs)
    # 扁平化 MultiIndex 列
    if isinstance(result.columns, pd.MultiIndex):
        result.columns = [
            col[0] if not col[1] else f"{col[0]}_{col[1]}" for col in result.columns
        ]
    return result


def group_topn(
    df: pd.DataFrame,
    by: str | list[str],
    value_col: str,
    n: int = 3,
    keep_cols: list[str] | None = None,
) -> pd.DataFrame:
    """取每个分组内 ``value_col`` 最大的前 n 行.

    keep_cols : 额外保留的列,None 表示保留全部列。
    """
    _check_frame(df)
    by_list = [by] if isinstance(by, str) else list(by)
    _resolve_columns(df, by_list + [value_col])
    if n < 1:
        raise ValueError("n 必须 >= 1")
    result = (
        df.sort_values(value_col, ascending=False)
        .groupby(by_list, group_keys=False)
        .head(n)
    )
    cols = by_list + ([value_col] if value_col not in by_list else [])
    if keep_cols:
        cols += [c for c in keep_cols if c not in cols]
    return result[cols].reset_index(drop=True)


def group_share(
    df: pd.DataFrame,
    by: str | list[str],
    value_col: str,
    pct_col: str | None = None,
) -> pd.DataFrame:
    """计算每组内 ``value_col`` 占该组合计的百分比,并追加百分比列。"""
    _check_frame(df)
    by_list = [by] if isinstance(by, str) else list(by)
    _resolve_columns(df, by_list + [value_col])
    pct_col = pct_col or f"{value_col}_pct"
    out = df.copy()
    totals = out.groupby(by_list)[value_col].transform("sum")
    out[pct_col] = (out[value_col] / totals * 100).round(2)
    return out


def group_cumulative(
    df: pd.DataFrame,
    by: str | list[str],
    value_col: str,
    sort_by: str | None = None,
) -> pd.DataFrame:
    """计算组内累计值(需配合排序使用,如时间序列的月累计)。"""
    _check_frame(df)
    by_list = [by] if isinstance(by, str) else list(by)
    _resolve_columns(df, by_list + [value_col])
    out = df.copy()
    if sort_by:
        _resolve_columns(df, [sort_by])
        out = out.sort_values(by_list + [sort_by])
    out[f"{value_col}_cumsum"] = out.groupby(by_list)[value_col].cumsum()
    return out.reset_index(drop=True)


def group_summary(
    df: pd.DataFrame,
    by: str | list[str],
    numeric_cols: list[str] | None = None,
) -> pd.DataFrame:
    """分组描述统计:count/mean/std/min/50%/max,列名扁平化。"""
    _check_frame(df)
    by_list = [by] if isinstance(by, str) else list(by)
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        numeric_cols = [c for c in numeric_cols if c not in by_list]
    _resolve_columns(df, by_list + numeric_cols)
    result = df.groupby(by_list)[numeric_cols].describe().round(2)
    result.columns = [f"{c[0]}_{c[1]}" for c in result.columns]
    return result.reset_index()
