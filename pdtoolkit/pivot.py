"""数据透视模块.

对 pandas 的 pivot_table / crosstab / melt 做易用的封装,
并提供带合计、TopN 筛选、占比等常见报表场景的便捷函数。
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from .utils import _check_frame, _resolve_columns


def pivot_report(
    df: pd.DataFrame,
    index: str | list[str],
    columns: str | list[str],
    values: str | list[str],
    aggfunc: str | Callable = "sum",
    fill_value: object = 0,
    margins: bool = True,
) -> pd.DataFrame:
    """生成透视报表.

    参数
    ----
    index : 行分组列。
    columns : 列分组列。
    values : 聚合值列。
    aggfunc : 聚合方式,默认 'sum'。
    margins : 是否显示行列合计,默认 True。
    """
    _check_frame(df)
    idx_fields = [index] if isinstance(index, str) else list(index)
    col_fields = [columns] if isinstance(columns, str) else list(columns)
    val_fields = [values] if isinstance(values, str) else list(values)
    _resolve_columns(df, idx_fields + col_fields + val_fields)
    return pd.pivot_table(
        df,
        index=index,
        columns=columns,
        values=values,
        aggfunc=aggfunc,
        fill_value=fill_value,
        margins=margins,
    )


def crosstab_pct(
    df: pd.DataFrame,
    row: str,
    col: str,
    normalize: str = "all",
    decimals: int = 2,
) -> pd.DataFrame:
    """交叉表占比分析.

    normalize : {'all', 'index', 'columns'}
        all      占总体比例;index 每行占比为 1;columns 每列占比为 1。
    返回百分比数值(0-100)。
    """
    _check_frame(df)
    _resolve_columns(df, [row, col])
    if normalize not in {"all", "index", "columns"}:
        raise ValueError("normalize 必须是 'all'、'index' 或 'columns'")
    ct = pd.crosstab(df[row], df[col], normalize=normalize)
    return (ct * 100).round(decimals)


def to_long(
    df: pd.DataFrame,
    id_cols: str | list[str],
    value_cols: list[str] | None = None,
    var_name: str = "variable",
    value_name: str = "value",
) -> pd.DataFrame:
    """宽表转长表(melt 封装).

    id_cols : 保持不变的标识列。
    value_cols : 需要展开的列,None 表示除 id_cols 外的全部列。
    """
    _check_frame(df)
    if isinstance(id_cols, str):
        id_cols = [id_cols]
    _resolve_columns(df, id_cols)
    if value_cols is None:
        value_cols = [c for c in df.columns if c not in id_cols]
    else:
        _resolve_columns(df, value_cols)
    return df.melt(id_vars=id_cols, value_vars=value_cols, var_name=var_name, value_name=value_name)


def pivot_with_totals(
    df: pd.DataFrame,
    index: str,
    columns: str,
    values: str,
    aggfunc: str = "sum",
) -> pd.DataFrame:
    """透视表并追加行/列合计,合计列命名为 '合计'."""
    pt = pivot_report(df, index, columns, values, aggfunc, margins=True)
    if isinstance(pt.columns, pd.MultiIndex):
        pt = pt.copy()
        pt.columns = ["_".join(str(x) for x in c if str(x) != "All") or "合计" for c in pt.columns]
    else:
        pt = pt.rename(columns={"All": "合计"}, index={"All": "合计"})
        if "合计" in pt.index:
            pt = pt.rename(index={"All": "合计"})
    return pt


def topn_pivot(
    df: pd.DataFrame,
    index: str,
    columns: str,
    values: str,
    top_n: int = 5,
    aggfunc: str = "sum",
) -> pd.DataFrame:
    """先按 ``values`` 汇总取每个 index 下 TopN 的 columns,再做透视。

    适用于"每个地区销量最高的 N 个产品"这类报表。
    """
    _check_frame(df)
    _resolve_columns(df, [index, columns, values])
    agg = df.groupby([index, columns], as_index=False)[values].sum()
    agg = agg.sort_values(values, ascending=False)
    top = agg.groupby(index, group_keys=False).head(top_n)
    return pd.pivot_table(top, index=index, columns=columns, values=values, aggfunc=aggfunc, fill_value=0)
