"""表格清洗模块.

涵盖列名规范化、缺失值处理、去重、字符串清洗、类型修复、异常值处理,
并提供一键式 :func:`quick_clean` 流水线。
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .utils import _check_frame, _resolve_columns


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """规范化列名:去首尾空格、转小写、空格/连字符转下划线、去除特殊字符.

    参数
    ----
    df : DataFrame
        输入表格。

    返回
    ----
    DataFrame
        列名已规范化的新表格(原表不变)。
    """
    _check_frame(df)
    out = df.copy()
    new_cols = []
    for col in out.columns:
        name = re.sub(r"[^\w\u4e00-\u9fff]+", "_", str(col).strip().lower())
        name = re.sub(r"_+", "_", name).strip("_")
        new_cols.append(name or "column")
    # 处理重名
    seen: dict[str, int] = {}
    final = []
    for name in new_cols:
        if name in seen:
            seen[name] += 1
            final.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            final.append(name)
    out.columns = final
    return out


def handle_missing(
    df: pd.DataFrame,
    strategy: str = "auto",
    columns: list[str] | None = None,
    fill_value: object = None,
) -> pd.DataFrame:
    """处理缺失值.

    参数
    ----
    df : DataFrame
    strategy : {'auto', 'drop', 'mean', 'median', 'mode', 'ffill', 'bfill', 'constant'}
        auto     : 数值列用中位数,非数值列用众数。
        drop     : 删除含缺失值的行。
        mean/median/mode : 用相应统计量填充(仅对数值列有效)。
        ffill/bfill      : 前向/后向填充。
        constant : 用 ``fill_value`` 填充。
    columns : 需要处理的列,None 表示全部列。
    fill_value : strategy='constant' 时的填充值。
    """
    _check_frame(df)
    if strategy not in {"auto", "drop", "mean", "median", "mode", "ffill", "bfill", "constant"}:
        raise ValueError(f"不支持的缺失值策略: {strategy!r}")
    out = df.copy()
    cols = _resolve_columns(out, columns)

    if strategy == "drop":
        return out.dropna(subset=cols).reset_index(drop=True)

    for col in cols:
        series = out[col]
        if not series.isna().any():
            continue
        if strategy == "auto":
            fill = series.median() if pd.api.types.is_numeric_dtype(series) else _mode(series)
        elif strategy == "mean":
            fill = series.mean() if pd.api.types.is_numeric_dtype(series) else _mode(series)
        elif strategy == "median":
            fill = series.median() if pd.api.types.is_numeric_dtype(series) else _mode(series)
        elif strategy == "mode":
            fill = _mode(series)
        elif strategy == "ffill":
            out[col] = series.ffill()
            continue
        elif strategy == "bfill":
            out[col] = series.bfill()
            continue
        else:  # constant
            fill = fill_value
        out[col] = series.fillna(fill)
    return out


def _mode(series: pd.Series) -> object:
    """安全取众数:全为空时返回 'Unknown',并列时取第一个。"""
    m = series.mode(dropna=True)
    return m.iloc[0] if not m.empty else "Unknown"


def remove_duplicates(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    keep: str = "first",
) -> pd.DataFrame:
    """删除重复行并重置索引。

    keep : {'first', 'last', False}
    """
    _check_frame(df)
    if keep not in {"first", "last", False}:
        raise ValueError("keep 必须是 'first'、'last' 或 False")
    subset = _resolve_columns(df, subset)
    return df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)


def clean_strings(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """清洗字符串:去首尾空格、压缩连续空白、空字符串转 NaN。"""
    _check_frame(df)
    out = df.copy()
    cols = _resolve_columns(out, columns)
    for col in cols:
        if pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            s = out[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
            out[col] = s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    return out


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """自动类型修复:可转数字的 object 列转数值,低基数列转 category。"""
    _check_frame(df)
    out = df.copy()
    for col in out.columns:
        s = out[col]
        # pandas 3.x 中字符串列为 'str' dtype(非 object),需同时判断
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            converted = pd.to_numeric(s, errors="coerce")
            # 仅在绝大部分非空值都能转换时才转数值
            non_null = s.notna().sum()
            if non_null and converted.notna().sum() / non_null >= 0.9:
                out[col] = converted
            elif s.nunique(dropna=True) / max(len(s), 1) < 0.05:
                out[col] = s.astype("category")
    return out


def cap_outliers(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "iqr",
    factor: float = 1.5,
) -> pd.DataFrame:
    """使用 IQR 或 Z-score 对数值列的异常值做缩尾处理(winsorize)。

    method : {'iqr', 'zscore'}
    factor : IQR 倍数或 Z-score 阈值。
    """
    _check_frame(df)
    if method not in {"iqr", "zscore"}:
        raise ValueError("method 必须是 'iqr' 或 'zscore'")
    out = df.copy()
    cols = [c for c in _resolve_columns(out, columns) if pd.api.types.is_numeric_dtype(out[c])]
    for col in cols:
        s = out[col].astype(float)
        if method == "iqr":
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            low, high = q1 - factor * iqr, q3 + factor * iqr
        else:
            mean, std = s.mean(), s.std()
            if not std or np.isnan(std):
                continue
            low, high = mean - factor * std, mean + factor * std
        out[col] = s.clip(lower=low, upper=high)
    return out


def drop_empty(df: pd.DataFrame, threshold: float = 1.0, axis: int = 1) -> pd.DataFrame:
    """删除缺失比例超过 ``threshold`` 的行或列。

    axis : 1 删除列,0 删除行。
    """
    _check_frame(df)
    ratio = df.isna().mean(axis=0 if axis == 1 else 1)
    keep = ratio[ratio < threshold].index
    return df.loc[:, keep] if axis == 1 else df.loc[keep, :]


def quick_clean(
    df: pd.DataFrame,
    normalize_cols: bool = True,
    missing: str = "auto",
    dedupe: bool = True,
    strings: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """一键清洗流水线,返回 (清洗后的表格, 清洗报告字典).

    依次执行:列名规范化 → 字符串清洗 → 类型修复 → 缺失值处理 → 去重。
    """
    _check_frame(df)
    report = {"rows_before": len(df), "cols_before": df.shape[1], "missing_before": int(df.isna().sum().sum())}
    out = df.copy()
    if normalize_cols:
        out = normalize_columns(out)
    if strings:
        out = clean_strings(out)
    out = fix_dtypes(out)
    out = handle_missing(out, strategy=missing)
    if dedupe:
        out = remove_duplicates(out)
    report.update(
        {
            "rows_after": len(out),
            "cols_after": out.shape[1],
            "missing_after": int(out.isna().sum().sum()),
            "rows_removed": report["rows_before"] - len(out),
        }
    )
    return out, report
