import pandas as pd


def _looks_like_sparse_pair(a, b):
    both_present = (a.notna() & b.notna()).mean()
    both_missing = (a.isna() & b.isna()).mean()
    one_present = ((a.notna() & b.isna()) | (a.isna() & b.notna())).mean()
    return one_present >= 0.60 and both_present <= 0.20, both_present, both_missing, one_present


def run_pattern_intelligence(df):
    """
    Detects column-level value patterns and construction-specific anomalies.
    Returns: column_patterns dataframe, sparse_pairs dataframe.
    """
    pattern_rows = []

    for col in df.columns:
        series = df[col]
        name = str(col).lower()
        non_null = series.dropna()

        row = {
            "column": str(col),
            "pattern_type": "general",
            "signal": "No major pattern detected.",
            "risk_level": "low"
        }

        if non_null.empty:
            row.update({"pattern_type": "empty_column", "signal": "Column has no usable values.", "risk_level": "low"})
        elif pd.api.types.is_numeric_dtype(series):
            zero_ratio = float((series == 0).mean())
            negative_count = int((series < 0).sum())
            high_outliers = 0
            if non_null.shape[0] >= 4:
                q1 = non_null.quantile(0.25)
                q3 = non_null.quantile(0.75)
                iqr = q3 - q1
                if iqr != 0:
                    high_outliers = int((series > q3 + 1.5 * iqr).sum())

            if any(x in name for x in ["amount", "cost", "budget", "invoice"]):
                row.update({
                    "pattern_type": "construction_financial_amount",
                    "signal": f"Negative values: {negative_count}; high outliers: {high_outliers}; zero ratio: {zero_ratio:.1%}.",
                    "risk_level": "high" if negative_count or high_outliers else "medium"
                })
            elif any(x in name for x in ["hour", "labor"]):
                over_24 = int((series > 24).sum())
                row.update({
                    "pattern_type": "construction_labor_hours",
                    "signal": f"Values over 24 hours: {over_24}; zero ratio: {zero_ratio:.1%}.",
                    "risk_level": "high" if over_24 else "medium"
                })
            elif zero_ratio > 0.50:
                row.update({"pattern_type": "zero_heavy_numeric", "signal": f"{zero_ratio:.1%} of values are zero.", "risk_level": "medium"})

        else:
            normalized = non_null.astype(str).str.strip().str.lower()
            dirty_spacing = int((non_null.astype(str) != non_null.astype(str).str.strip()).sum())
            case_duplicates = int(max(normalized.nunique(dropna=True) - non_null.astype(str).nunique(dropna=True), 0))

            if any(x in name for x in ["vendor", "contractor", "supplier", "subcontractor"]):
                row.update({
                    "pattern_type": "vendor_name_consistency",
                    "signal": f"Potential case/spacing variants: {case_duplicates}; values with extra spaces: {dirty_spacing}.",
                    "risk_level": "medium" if case_duplicates or dirty_spacing else "low"
                })
            elif any(x in name for x in ["project", "job", "cost code", "cost_code"]):
                missing = int(series.isna().sum())
                row.update({
                    "pattern_type": "construction_identifier",
                    "signal": f"Unique values: {series.nunique(dropna=True)}; missing identifiers: {missing}.",
                    "risk_level": "high" if missing else "medium"
                })

        pattern_rows.append(row)

    numeric_cols = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
    sparse_rows = []

    for i, col_a in enumerate(numeric_cols):
        for col_b in numeric_cols[i + 1:]:
            is_sparse, both_present, both_missing, one_present = _looks_like_sparse_pair(df[col_a], df[col_b])
            if is_sparse:
                sparse_rows.append({
                    "column_a": str(col_a),
                    "column_b": str(col_b),
                    "one_present_ratio": round(float(one_present), 3),
                    "both_present_ratio": round(float(both_present), 3),
                    "both_missing_ratio": round(float(both_missing), 3),
                    "interpretation": "Columns may be mutually exclusive business fields. Do not blindly fill missing values."
                })

    return pd.DataFrame(pattern_rows), pd.DataFrame(sparse_rows)
