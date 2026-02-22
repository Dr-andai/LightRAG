"""
CSV loader for the education spending indicator.

Handles the common OECD CSV layout where:
  - Column 0 (or a column named 'Country'/'Economy') = country name
  - Remaining columns = years (e.g. 2000, 2001, ... 2023)
  - Values = education expenditure as % of GDP

The text summary produced by `summarize_for_rag()` is prepended to the PDF
text before LightRAG ingestion so the graph can link spending numbers to
policy entities (countries, targets, goals).

Answer to Q4 (temporal): We include all year columns in the summary so
LightRAG can build edges between a COUNTRY entity and its spending value at
each year. The 2025 OECD report references historic baselines; the CSV
provides the empirical series to compare against.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_education_spending_csv(csv_path: str | Path) -> pd.DataFrame:
    """
    Load the education spending CSV into a cleaned DataFrame.

    Attempts to auto-detect the country column and year columns.
    """
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    return df


def _detect_country_column(df: pd.DataFrame) -> str:
    """Return the name of the column most likely to contain country names."""
    candidates = [c for c in df.columns if c.lower() in {"country", "economy", "nation", "location"}]
    if candidates:
        return candidates[0]
    # Fall back to first column
    return df.columns[0]


def _detect_year_columns(df: pd.DataFrame, country_col: str) -> list[str]:
    """Return columns that look like years (4-digit integers)."""
    year_cols = []
    for col in df.columns:
        if col == country_col:
            continue
        try:
            year = int(str(col).strip())
            if 1950 <= year <= 2030:
                year_cols.append(col)
        except ValueError:
            continue
    return year_cols


def _detect_value_column(df: pd.DataFrame, exclude_cols: list[str]) -> str | None:
    """
    Return the column most likely to contain numeric indicator values.

    Strategy:
      1. Check for common keyword hints in the column name.
      2. Fall back to the first numeric column not already excluded.
    """
    hints = ("value", "obs_value", "observation_value", "total", "expenditure",
             "spend", "percent", "share", "gdp", "amount", "indicator")
    cols_lower = {c.lower(): c for c in df.columns if c not in exclude_cols}

    # Keyword match (substring, not exact)
    for col_lower, col_orig in cols_lower.items():
        if any(h in col_lower for h in hints):
            return col_orig

    # Fallback: first numeric column
    for col in df.columns:
        if col not in exclude_cols and pd.api.types.is_numeric_dtype(df[col]):
            return col

    return None


def summarize_for_rag(df: pd.DataFrame) -> str:
    """
    Convert the DataFrame to a text block for LightRAG ingestion.

    Format:
        ## Education Expenditure Data (Government Spending as % of GDP)
        <Country>: <year>: <value>%, <year>: <value>%, ...
        ...
    """
    country_col = _detect_country_column(df)
    year_cols = _detect_year_columns(df, country_col)

    if not year_cols:
        # If no year columns detected, just dump the whole frame as CSV text
        return "## Education Expenditure Data\n" + df.to_string(index=False)

    lines = [
        "## Education Expenditure Data (Government Spending as % of GDP)",
        f"Source indicator: Government expenditure on education as % of GDP",
        f"Years covered: {year_cols[0]} – {year_cols[-1]}",
        "",
    ]

    for _, row in df.iterrows():
        country = str(row[country_col]).strip()
        if not country or country.lower() in {"nan", "total", "average", "oecd"}:
            continue

        values: dict[str, str] = {}
        for yr in year_cols:
            val = row[yr]
            if pd.notna(val):
                try:
                    values[str(yr)] = f"{float(val):.2f}%"
                except (ValueError, TypeError):
                    values[str(yr)] = str(val)

        if values:
            vals_str = ", ".join(f"{k}: {v}" for k, v in values.items())
            lines.append(f"{country}: {vals_str}")

    return "\n".join(lines)


def extract_country_data(mentioned_text: str, df: pd.DataFrame) -> pd.DataFrame:
    """
    Return tidy [country, year, value] rows for every country mentioned in
    the given text.

    Matching strategy (applied in order, first hit wins):
      1. Exact: full country name is a substring of the text.
      2. Token: every significant word (≥4 chars) from the country name
         appears in the text — catches "the United States" vs "United States".
    """
    latest = get_latest_values(df)
    if latest.empty:
        return latest

    _STOP = {"and", "the", "of", "for", "rep.", "republic", "democratic",
             "kingdom", "islands", "island"}
    text_lower = mentioned_text.lower()

    def _matches(country_name: str) -> bool:
        name = str(country_name).strip().lower()
        # 1. Exact substring
        if name in text_lower:
            return True
        # 2. Token-level: significant words all present in text
        tokens = [w.strip(".,()") for w in name.split()
                  if len(w) >= 4 and w not in _STOP]
        return bool(tokens) and all(t in text_lower for t in tokens)

    mask = latest["country"].apply(_matches)
    return latest[mask].sort_values("value", ascending=False).reset_index(drop=True)


def get_time_series(country_names: list[str], df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a wide-format DataFrame indexed by year with countries as columns,
    suitable for st.line_chart.

    Handles both wide format (year columns as headers) and long format
    (separate Year / value columns).  Falls back to top-10 countries by
    latest value when country_names is empty or none match.
    """
    _EMPTY = pd.DataFrame()
    country_col = _detect_country_column(df)
    year_cols = _detect_year_columns(df, country_col)

    # ── Wide format ───────────────────────────────────────────────────────────
    if year_cols:
        mask = df[country_col].isin(country_names)
        subset = df[mask][[country_col] + year_cols].copy()
        if subset.empty:
            subset = df[[country_col] + year_cols].copy()
        subset = subset.set_index(country_col).T
        subset.index = subset.index.astype(int)
        subset.index.name = "Year"
        return subset

    # ── Long format ───────────────────────────────────────────────────────────
    cols_lower = {c.lower(): c for c in df.columns}
    year_col = next((cols_lower[k] for k in ("time", "year", "date", "period") if k in cols_lower), None)
    value_col = _detect_value_column(df, [country_col] + ([year_col] if year_col else []))

    if not year_col or not value_col:
        return _EMPTY

    working = df[[country_col, year_col, value_col]].copy()
    working[year_col] = pd.to_numeric(working[year_col], errors="coerce")
    working = working.dropna(subset=[year_col, value_col])
    working[year_col] = working[year_col].astype(int)

    mask = working[country_col].isin(country_names)
    subset = working[mask]
    if subset.empty:
        # Fall back to top-10 countries by most recent mean value
        top = (
            working.groupby(country_col)[value_col]
            .mean()
            .nlargest(10)
            .index.tolist()
        )
        subset = working[working[country_col].isin(top)]

    pivoted = subset.pivot_table(
        index=year_col, columns=country_col, values=value_col, aggfunc="mean"
    )
    pivoted.index.name = "Year"
    return pivoted


def get_latest_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a tidy DataFrame with [country, year, value] for the Streamlit table.

    Handles two common OECD CSV layouts:
      Wide format: columns are years (2000, 2001, ..., 2023)
      Long format: columns like LOCATION/Country, TIME/Year, Value
    """
    _EMPTY = pd.DataFrame(columns=["country", "year", "value"])

    country_col = _detect_country_column(df)
    year_cols = _detect_year_columns(df, country_col)

    # ── Wide format ───────────────────────────────────────────────────────────
    if year_cols:
        records = []
        for _, row in df.iterrows():
            country = str(row[country_col]).strip()
            for yr in reversed(year_cols):
                val = row[yr]
                if pd.notna(val):
                    try:
                        records.append({"country": country, "year": int(yr), "value": float(val)})
                    except (ValueError, TypeError):
                        pass
                    break
        return pd.DataFrame(records) if records else _EMPTY

    # ── Long format (e.g. OECD LOCATION / TIME / Value) ──────────────────────
    cols_lower = {c.lower(): c for c in df.columns}
    year_col = next((cols_lower[k] for k in ("time", "year", "date", "period") if k in cols_lower), None)
    value_col = _detect_value_column(df, exclude_cols=[country_col] + ([year_col] if year_col else []))

    if value_col is None or year_col is None:
        return _EMPTY

    records = []
    for _, row in df.iterrows():
        country = str(row[country_col]).strip()
        try:
            records.append({
                "country": country,
                "year": int(float(str(row[year_col]))),
                "value": float(row[value_col]),
            })
        except (ValueError, TypeError):
            pass

    if not records:
        return _EMPTY

    # Keep only the most recent year per country
    tidy = pd.DataFrame(records)
    return tidy.sort_values("year").groupby("country", as_index=False).last()
