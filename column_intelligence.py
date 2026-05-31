import pandas as pd


def build_column_intelligence(df):
    """Build a neutral, client-facing column intelligence summary.

    This function intentionally returns only business-neutral fields so the UI
    does not expose internal industry-specific labels or implementation notes.
    """
    rows = []

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()

        missing_percent = round(float(series.isna().mean() * 100), 2)
        unique_count = int(series.nunique(dropna=True))
        unique_ratio = round(float(unique_count / max(len(series), 1)), 3)

        if pd.api.types.is_numeric_dtype(series):
            detected_type = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            detected_type = "date"
        else:
            if unique_ratio <= 0.25:
                detected_type = "categorical"
            elif unique_ratio >= 0.80:
                detected_type = "high_cardinality_text_or_id"
            else:
                detected_type = "text"

        rows.append({
            "column": str(col),
            "detected_type": detected_type,
            "missing_percent": missing_percent,
            "unique_count": unique_count,
            "unique_ratio": unique_ratio,
        })

    return pd.DataFrame(rows)
