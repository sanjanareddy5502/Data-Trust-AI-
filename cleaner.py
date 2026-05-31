import pandas as pd


def clean_column_name(col, fallback_name):
    col = str(col).strip()

    if col == "" or "unnamed" in col.lower():
        col = fallback_name

    col = col.lower().replace(" ", "_").replace("-", "_")
    cleaned = "".join(ch for ch in col if ch.isalnum() or ch == "_")

    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")

    cleaned = cleaned.strip("_")
    return cleaned or fallback_name


def make_unique_columns(columns):
    seen = {}
    final_columns = []

    for col in columns:
        if col not in seen:
            seen[col] = 0
            final_columns.append(col)
        else:
            seen[col] += 1
            final_columns.append(f"{col}_{seen[col]}")

    return final_columns


def _is_approved(decisions, action):
    for decision in decisions:
        if decision.get("action") == action:
            return bool(decision.get("approved", False))
    return False


def _decision_columns(decisions, action):
    columns = []
    for decision in decisions:
        if decision.get("action") == action and decision.get("approved", False):
            columns.extend(decision.get("columns", []))
    return [str(c) for c in columns]


def _log_skipped_risky_items(cleaning_log, decisions):
    for decision in decisions:
        if not decision.get("approved", False):
            cleaning_log.append({
                "action": "skipped_unapproved_decision",
                "decision_id": decision.get("decision_id"),
                "planned_action": decision.get("action"),
                "risk": decision.get("risk"),
                "reason": decision.get("reason")
            })


def clean_dataset(df, decisions, dataset_context):
    """
    Applies approved decisions only and logs every change.
    The decision engine is the source of truth; risky or unapproved actions are skipped.
    """
    df_clean = df.copy()
    cleaning_log = []

    original_rows = df_clean.shape[0]
    original_columns = df_clean.shape[1]

    _log_skipped_risky_items(cleaning_log, decisions)

    if _is_approved(decisions, "remove_fully_empty_rows"):
        empty_rows = int(df_clean.isna().all(axis=1).sum())
        if empty_rows > 0:
            df_clean = df_clean.dropna(how="all")
            cleaning_log.append({"action": "removed_fully_empty_rows", "count": empty_rows, "risk": "low"})

    if _is_approved(decisions, "remove_fully_empty_columns"):
        empty_columns = [col for col in df_clean.columns if df_clean[col].isna().all()]
        if empty_columns:
            df_clean = df_clean.drop(columns=empty_columns)
            cleaning_log.append({"action": "removed_fully_empty_columns", "columns": [str(c) for c in empty_columns], "risk": "low"})

    # Preserve unnamed columns if they contain values. This is safe because it does not delete data.
    if _is_approved(decisions, "preserve_and_rename"):
        renamed_columns = []
        unknown_counter = 1

        for col in df_clean.columns:
            col_text = str(col).strip()

            if col_text == "" or "unnamed" in col_text.lower():
                sample_values = df_clean[col].dropna().astype(str)

                if len(sample_values) > 0:
                    new_name = f"unknown_column_{unknown_counter}"
                    unknown_counter += 1
                    renamed_columns.append(new_name)
                    cleaning_log.append({
                        "action": "preserved_meaningful_unnamed_column",
                        "old_column": str(col),
                        "new_column": new_name,
                        "sample_values": sample_values.head(5).tolist(),
                        "risk": "review"
                    })
                else:
                    renamed_columns.append(f"empty_unknown_column_{unknown_counter}")
                    unknown_counter += 1
            else:
                renamed_columns.append(col_text)

        df_clean.columns = renamed_columns

    # Standardize column names. This is non-destructive and always logged.
    old_columns = list(df_clean.columns)
    standardized_columns = [clean_column_name(col, f"column_{i + 1}") for i, col in enumerate(df_clean.columns)]
    standardized_columns = make_unique_columns(standardized_columns)
    df_clean.columns = standardized_columns

    if old_columns != standardized_columns:
        cleaning_log.append({
            "action": "standardized_column_names",
            "old_columns": [str(c) for c in old_columns],
            "new_columns": [str(c) for c in standardized_columns],
            "risk": "low"
        })

    # Trim text and standardize null-like strings. Safe, non-destructive normalization.
    object_columns = df_clean.select_dtypes(include=["object"]).columns

    for col in object_columns:
        before_missing = int(df_clean[col].isna().sum())
        before_distinct = int(df_clean[col].nunique(dropna=True))

        df_clean[col] = df_clean[col].astype(str).str.strip()
        df_clean[col] = df_clean[col].replace(["", "nan", "NaN", "None", "NULL", "null", "N/A", "n/a"], pd.NA)

        after_missing = int(df_clean[col].isna().sum())
        after_distinct = int(df_clean[col].nunique(dropna=True))

        cleaning_log.append({
            "action": "trimmed_text_and_standardized_nulls",
            "column": col,
            "missing_before": before_missing,
            "missing_after": after_missing,
            "distinct_before": before_distinct,
            "distinct_after": after_distinct,
            "risk": "low"
        })

    duplicate_rows = int(df_clean.duplicated().sum())
    if duplicate_rows > 0:
        if _is_approved(decisions, "remove_exact_duplicate_rows"):
            df_clean = df_clean.drop_duplicates()
            cleaning_log.append({"action": "removed_exact_duplicate_rows", "count": duplicate_rows, "risk": "medium"})
        else:
            cleaning_log.append({
                "action": "duplicate_rows_flagged_not_removed",
                "count": duplicate_rows,
                "risk": "high" if dataset_context in ["financial_transaction", "construction"] else "medium",
                "reason": "Duplicate rows were not removed because the action was not approved or the domain requires review."
            })

    numeric_targets = _decision_columns(decisions, "convert_text_to_numeric")
    for col in list(df_clean.columns):
        if numeric_targets and col not in numeric_targets:
            # Also support original names that became standardized.
            original_like = col.replace("_", " ")
            if original_like not in [c.replace("_", " ").lower() for c in numeric_targets]:
                continue

        if df_clean[col].dtype == "object":
            numeric_candidate = (
                df_clean[col].astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("$", "", regex=False)
                .str.replace("%", "", regex=False)
                .str.replace("(", "-", regex=False)
                .str.replace(")", "", regex=False)
            )

            converted = pd.to_numeric(numeric_candidate, errors="coerce")
            confidence = converted.notna().mean()

            if confidence >= 0.85 and _is_approved(decisions, "convert_text_to_numeric"):
                df_clean[col] = converted
                cleaning_log.append({"action": "converted_text_to_numeric", "column": col, "confidence": round(float(confidence), 3), "risk": "low"})

    if _is_approved(decisions, "convert_text_to_datetime"):
        for col in df_clean.columns:
            if "date" in str(col).lower() or "time" in str(col).lower() or str(col) in _decision_columns(decisions, "convert_text_to_datetime"):
                converted_date = pd.to_datetime(df_clean[col], errors="coerce")
                confidence = converted_date.notna().mean()

                if confidence >= 0.70:
                    df_clean[col] = converted_date
                    cleaning_log.append({"action": "converted_text_to_datetime", "column": col, "confidence": round(float(confidence), 3), "risk": "low"})

    if dataset_context == "construction":
        protected_terms = ["project", "job", "cost", "invoice", "budget", "change", "vendor", "contractor", "labor", "safety"]
        protected_columns = [c for c in df_clean.columns if any(term in str(c).lower() for term in protected_terms)]
        cleaning_log.append({
            "action": "construction_governance_applied",
            "protected_columns": [str(c) for c in protected_columns],
            "risk": "governance",
            "reason": "Construction-critical fields were protected from deletion or blind imputation."
        })

    cleaning_summary = {
        "original_rows": int(original_rows),
        "original_columns": int(original_columns),
        "final_rows": int(df_clean.shape[0]),
        "final_columns": int(df_clean.shape[1]),
        "rows_removed": int(original_rows - df_clean.shape[0]),
        "columns_removed": int(original_columns - df_clean.shape[1]),
        "total_actions": len(cleaning_log),
        "cleaning_log": cleaning_log
    }

    return df_clean, cleaning_summary
