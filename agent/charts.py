"""Automatic Plotly chart generation from SQL query result rows."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_TIME_COL_HINTS = ("month", "date", "year", "quarter", "week", "day", "cohort")
_ID_COL_HINTS = ("buyer_id", "line_id", "invoice", "customer_id")
_MAX_BAR_CATEGORIES = 20


def _is_numeric_series(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))


def _is_time_column(col_name: str) -> bool:
    low = col_name.lower()
    return any(hint in low for hint in _TIME_COL_HINTS)


def _is_id_column(col_name: str) -> bool:
    low = col_name.lower()
    return low in _ID_COL_HINTS or low.endswith("_id")


def _humanize_label(col_name: str) -> str:
    return col_name.replace("_", " ").strip().title()


def build_chart(
    rows: list[dict[str, Any]],
    *,
    title: str | None = None,
) -> go.Figure | None:
    """Build a clean Plotly Figure from query result rows, or None if unsuitable for charting."""
    if not rows or len(rows) < 2:
        return None

    df = pd.DataFrame(rows)
    if df.shape[1] < 2:
        return None

    numeric_cols = [
        c for c in df.columns if _is_numeric_series(df[c]) and not _is_id_column(c)
    ]
    if not numeric_cols:
        return None

    time_cols = [c for c in df.columns if _is_time_column(c) and c not in numeric_cols]
    cat_cols = [
        c
        for c in df.columns
        if c not in numeric_cols and not pd.api.types.is_bool_dtype(df[c])
    ]

    # Prefer a time-series line chart when a time column is present.
    if time_cols:
        x_col = time_cols[0]
        y_col = numeric_cols[0]
        plot_df = df.sort_values(x_col)
        fig = px.line(
            plot_df,
            x=x_col,
            y=y_col,
            markers=True,
            title=title or f"{_humanize_label(y_col)} by {_humanize_label(x_col)}",
            labels={x_col: _humanize_label(x_col), y_col: _humanize_label(y_col)},
            template="plotly_white",
        )
        fig.update_layout(
            margin={"l": 40, "r": 20, "t": 50, "b": 40},
            hovermode="x unified",
        )
        return fig

    # Otherwise build a clean bar chart for categorical comparisons.
    if cat_cols:
        x_col = cat_cols[0]
        y_col = numeric_cols[0]
        plot_df = df.head(_MAX_BAR_CATEGORIES).copy()
        plot_df[x_col] = plot_df[x_col].astype(str)

        max_label_len = int(plot_df[x_col].str.len().max() or 0)
        horizontal = len(plot_df) > 8 or max_label_len > 18

        if horizontal:
            plot_df = plot_df.iloc[::-1]
            fig = px.bar(
                plot_df,
                x=y_col,
                y=x_col,
                orientation="h",
                title=title or f"{_humanize_label(y_col)} by {_humanize_label(x_col)}",
                labels={x_col: _humanize_label(x_col), y_col: _humanize_label(y_col)},
                template="plotly_white",
            )
        else:
            fig = px.bar(
                plot_df,
                x=x_col,
                y=y_col,
                title=title or f"{_humanize_label(y_col)} by {_humanize_label(x_col)}",
                labels={x_col: _humanize_label(x_col), y_col: _humanize_label(y_col)},
                template="plotly_white",
            )
        fig.update_layout(margin={"l": 40, "r": 20, "t": 50, "b": 40})
        return fig

    return None


def build_chart_json(
    rows: list[dict[str, Any]],
    *,
    title: str | None = None,
) -> dict[str, Any] | None:
    """Return a JSON-serializable Plotly figure dict for API responses, or None."""
    fig = build_chart(rows, title=title)
    if fig is None:
        return None
    return json.loads(fig.to_json())
