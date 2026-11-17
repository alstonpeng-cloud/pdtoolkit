"""时间序列模块.

封装时间列解析、重采样、滚动统计、滞后/差分特征、时间特征工程与时间缺口补齐。
"""

from __future__ import annotations

import pandas as pd

from .utils import _check_frame, _resolve_columns


def to_datetime_safe(df: pd.DataFrame, column: str, errors: str = "coerce") -> pd.DataFrame:
    """将指定列解析为 datetime64,返回新表格。"""
    _check_frame(df)
    _resolve_columns(df, [column])
    out = df.copy()
    out[column] = pd.to_datetime(out[column], errors=errors)
    return out


def resample(
    df: pd.DataFrame,
    time_col: str,
    freq: str = "D",
    aggs: dict[str, str] | None = None,
) -> pd.DataFrame:
    """按时间频率重采样聚合.

    freq : pandas 频率别名,如 'D' 天、'W' 周、'M' 月、'H' 小时。
    aggs : 列聚合字典,None 时对所有数值列求和。
    """
    _check_frame(df)
    _resolve_columns(df, [time_col])
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    out = out.dropna(subset=[time_col]).set_index(time_col).sort_index()
    if aggs is None:
        aggs = {c: "sum" for c in out.select_dtypes(include="number").columns}
    _resolve_columns(out, list(aggs.keys()))
    # pandas 3.x 起 'M'/'H' 等别名改为 'ME'/'h',做兼容映射
    freq_alias = {"M": "ME", "Y": "YE", "H": "h", "T": "min", "S": "s"}
    freq = freq_alias.get(freq, freq)
    return out.resample(freq).agg(aggs)


def add_rolling(
    df: pd.DataFrame,
    value_col: str,
    windows: list[int] | None = None,
    stats: list[str] | None = None,
) -> pd.DataFrame:
    """添加滚动统计特征(如 7 日均值、7 日标准差)。

    windows : 窗口大小列表,默认 [3, 7]。
    stats : 统计方式列表,默认 ['mean']。
    """
    _check_frame(df)
    _resolve_columns(df, [value_col])
    windows = windows or [3, 7]
    stats = stats or ["mean"]
    out = df.copy()
    for w in windows:
        if w < 1:
            raise ValueError("窗口大小必须 >= 1")
        roller = out[value_col].rolling(window=w, min_periods=1)
        for stat in stats:
            out[f"{value_col}_roll{w}_{stat}"] = getattr(roller, stat)()
    return out


def add_lag(df: pd.DataFrame, value_col: str, lags: list[int] | None = None) -> pd.DataFrame:
    """添加滞后特征(上一期/上几期的值)。默认滞后 [1, 7]。"""
    _check_frame(df)
    _resolve_columns(df, [value_col])
    lags = lags or [1, 7]
    out = df.copy()
    for lag in lags:
        if lag < 1:
            raise ValueError("滞后阶数必须 >= 1")
        out[f"{value_col}_lag{lag}"] = out[value_col].shift(lag)
    return out


def add_diff(df: pd.DataFrame, value_col: str, periods: int = 1) -> pd.DataFrame:
    """添加差分特征,常用于去除趋势。"""
    _check_frame(df)
    _resolve_columns(df, [value_col])
    out = df.copy()
    out[f"{value_col}_diff{periods}"] = out[value_col].diff(periods)
    return out


def add_time_features(
    df: pd.DataFrame,
    time_col: str,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """从时间列提取特征(年/月/日/星期/季度/小时等).

    features 可选:year, month, day, dayofweek, dayofyear, quarter, week, hour, is_weekend
    默认提取常用特征。
    """
    _check_frame(df)
    _resolve_columns(df, [time_col])
    valid = {"year", "month", "day", "dayofweek", "dayofyear", "quarter", "week", "hour", "is_weekend"}
    features = features or ["year", "month", "day", "dayofweek", "quarter", "is_weekend"]
    invalid = set(features) - valid
    if invalid:
        raise ValueError(f"不支持的时间特征: {invalid},可选: {sorted(valid)}")
    # pandas 3.x 中 dayofweek 已弃用,改用 day_of_week
    dt_attr = {"dayofweek": "day_of_week", "dayofyear": "day_of_year"}
    out = df.copy()
    dt = pd.to_datetime(out[time_col], errors="coerce")
    for feature in features:
        if feature == "is_weekend":
            out[f"{time_col}_is_weekend"] = dt.dt.day_of_week >= 5
        elif feature == "week":
            out[f"{time_col}_week"] = dt.dt.isocalendar().week.astype("Int64")
        else:
            out[f"{time_col}_{feature}"] = getattr(dt.dt, dt_attr.get(feature, feature))
    return out


def fill_time_gaps(
    df: pd.DataFrame,
    time_col: str,
    freq: str = "D",
    method: str = "ffill",
) -> pd.DataFrame:
    """补齐缺失的时间点,并对数值列按指定方式填充.

    先将时间列设为索引,按 freq 重新生成完整时间轴,再填充缺失值。
    method : {'ffill', 'bfill', 'mean', 'zero'}。
    """
    _check_frame(df)
    _resolve_columns(df, [time_col])
    if method not in {"ffill", "bfill", "mean", "zero"}:
        raise ValueError("method 必须是 'ffill'、'bfill'、'mean' 或 'zero'")
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    out = out.dropna(subset=[time_col]).set_index(time_col).sort_index()
    full_idx = pd.date_range(out.index.min(), out.index.max(), freq=freq)
    out = out.reindex(full_idx)
    out.index.name = time_col
    num_cols = out.select_dtypes(include="number").columns
    if method == "zero":
        out[num_cols] = out[num_cols].fillna(0)
    elif method == "mean":
        out[num_cols] = out[num_cols].fillna(out[num_cols].mean())
    else:
        out[num_cols] = getattr(out[num_cols], method)()
    return out.reset_index()
