def _column_blob(df):
    return " ".join([str(c).lower().replace("_", " ") for c in df.columns])


def detect_dataset_context(df):
    """
    Lightweight domain/context detector.
    Construction is intentionally prioritized because this product's first vertical focus is construction data reliability.
    """
    cols = _column_blob(df)

    construction_terms = [
        "project", "job", "job number", "cost code", "costcode", "change order", "rfi", "submittal",
        "contractor", "subcontractor", "vendor", "supplier", "invoice", "budget", "actual cost",
        "labor", "crew", "equipment", "material", "uom", "safety", "incident", "inspection"
    ]
    construction_hits = sum(1 for term in construction_terms if term in cols)
    if construction_hits >= 2:
        return "construction"

    if any(x in cols for x in ["debit", "credit", "memo", "vendor", "account", "transaction"]):
        return "financial_transaction"

    if any(x in cols for x in ["order", "sales", "revenue", "customer", "product"]):
        return "sales_or_ecommerce"

    if any(x in cols for x in ["employee", "salary", "department", "hire"]):
        return "hr"

    if any(x in cols for x in ["stock", "inventory", "warehouse", "sku"]):
        return "inventory"

    return "general_business"


def _decision(issue, action, risk, confidence, reason, requires_approval=False, columns=None):
    return {
        "decision_id": issue,
        "issue": issue,
        "action": action,
        "risk": risk,
        "confidence": confidence,
        "requires_approval": bool(requires_approval),
        "approved": not bool(requires_approval),
        "columns": columns or [],
        "reason": reason
    }


def decide_cleaning_actions(profile, dataset_context):
    """
    Converts profiler findings into explicit decision objects.
    Enterprise rule: low-risk fixes can be auto-approved; risky fixes require user approval or are flagged only.
    """
    decisions = []

    if profile["fully_empty_rows"] > 0:
        decisions.append(_decision(
            "fully_empty_rows", "remove_fully_empty_rows", "low", 0.99,
            "Rows with no values contain no usable information."
        ))

    if profile["fully_empty_columns"]:
        decisions.append(_decision(
            "fully_empty_columns", "remove_fully_empty_columns", "low", 0.99,
            "Columns with no values contain no usable information.",
            columns=profile["fully_empty_columns"]
        ))

    if profile["unnamed_columns"]:
        decisions.append(_decision(
            "unnamed_columns", "preserve_and_rename", "medium", 0.80,
            "Unnamed columns may contain important exported report values, so they are preserved and renamed instead of deleted.",
            requires_approval=False,
            columns=profile["unnamed_columns"]
        ))

    if profile["duplicate_rows"] > 0:
        if dataset_context in ["financial_transaction", "construction"]:
            decisions.append(_decision(
                "duplicate_rows", "flag_review_not_remove", "high", 0.92,
                "Duplicate-looking rows can be valid in financial or construction data, such as repeated invoices, labor entries, or project cost lines.",
                requires_approval=False
            ))
        else:
            decisions.append(_decision(
                "duplicate_rows", "remove_exact_duplicate_rows", "medium", 0.85,
                "Exact duplicate rows usually add noise, but removal is still reviewable.",
                requires_approval=True
            ))

    if profile["possible_numeric_columns"]:
        decisions.append(_decision(
            "numeric_text_columns", "convert_text_to_numeric", "low", 0.90,
            "Columns with strong numeric pattern can be safely converted.",
            columns=profile["possible_numeric_columns"]
        ))

    if profile["possible_date_columns"]:
        decisions.append(_decision(
            "date_text_columns", "convert_text_to_datetime", "low", 0.88,
            "Columns with strong date pattern can be safely converted.",
            columns=profile["possible_date_columns"]
        ))

    if profile["high_missing_columns"]:
        decisions.append(_decision(
            "high_missing_columns", "flag_review_not_drop", "medium", 0.82,
            "High-missing columns may still contain important business signals and should not be dropped automatically.",
            columns=profile["high_missing_columns"]
        ))

    if dataset_context == "construction":
        decisions.append(_decision(
            "construction_policy", "apply_construction_governance", "high", 0.95,
            "Construction mode protects project IDs, cost codes, invoice amounts, change orders, labor hours, vendors, and safety fields from unsafe automatic changes."
        ))

    return decisions
