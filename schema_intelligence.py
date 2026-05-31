import re
import pandas as pd


CONSTRUCTION_SCHEMA = {
    "project_id": ["project id", "job id", "job number", "project number", "contract id"],
    "project_name": ["project name", "job name", "site name", "worksite", "site"],
    "cost_code": ["cost code", "costcode", "phase code", "wbs", "division", "csi code"],
    "vendor_name": ["vendor", "supplier", "subcontractor", "contractor", "company", "trade partner"],
    "invoice_number": ["invoice", "invoice no", "invoice number", "bill number", "ap number"],
    "invoice_amount": ["invoice amount", "amount", "cost", "actual cost", "expense", "paid amount"],
    "budget_amount": ["budget", "estimated cost", "estimate", "baseline budget", "contract value"],
    "change_order": ["change order", "co number", "change request", "variation", "change amount"],
    "rfi": ["rfi", "request for information"],
    "submittal": ["submittal", "submittal id", "submittal status"],
    "labor_hours": ["labor hours", "hours", "manhours", "crew hours", "work hours"],
    "equipment_id": ["equipment", "equipment id", "machine", "asset id", "fleet id"],
    "material": ["material", "item", "material description", "sku", "part"],
    "unit_of_measure": ["uom", "unit", "units", "measure", "unit of measure"],
    "safety_incident": ["incident", "safety", "injury", "near miss", "osha", "severity"],
    "date": ["date", "start date", "end date", "invoice date", "due date", "created date"],
    "location": ["location", "city", "state", "site address", "county", "region"]
}

GENERAL_SCHEMA = {
    "customer_name": ["customer", "client", "buyer", "account holder"],
    "transaction_date": ["transaction date", "posting date", "order date", "date"],
    "transaction_number": ["transaction number", "reference number", "check number", "number"],
    "memo": ["memo", "description", "note", "details"],
    "account": ["account", "ledger account", "account name"],
    "category": ["category", "class", "department", "type"],
    "debit": ["debit", "withdrawal", "money out", "expense", "charge"],
    "credit": ["credit", "deposit", "money in", "income", "payment"],
    "sales": ["sales", "revenue", "amount", "total"],
    "quantity": ["quantity", "qty", "units sold"],
    "product_name": ["product", "item", "sku", "product name"],
    "region": ["region", "state", "city", "country", "territory"]
}

SEMANTIC_SCHEMA = {**GENERAL_SCHEMA, **CONSTRUCTION_SCHEMA}


def _normalize(text):
    text = str(text).lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _score_column(col_text, sample_text, examples):
    combined = f"{col_text} {sample_text}".strip()
    best = 0.0

    for example in examples:
        ex = _normalize(example)
        if not ex:
            continue

        if ex == col_text:
            best = max(best, 0.98)
        elif ex in col_text:
            best = max(best, 0.92)
        elif any(token in col_text.split() for token in ex.split()):
            overlap = len(set(ex.split()) & set(col_text.split())) / max(len(set(ex.split())), 1)
            best = max(best, 0.55 + (0.30 * overlap))
        elif ex in combined:
            best = max(best, 0.62)

    return round(min(best, 0.99), 3)


def infer_column_meanings(df):
    """
    Lightweight semantic schema inference designed for Streamlit Cloud.
    No large embedding model is required, so the intelligence layer stays reliable.
    """
    results = []

    for col in df.columns:
        col_text = _normalize(col)
        sample_values = df[col].dropna().astype(str).head(5).tolist()
        sample_text = _normalize(" ".join(sample_values[:3]))

        best_match = "unknown"
        best_score = 0.0

        for target, examples in SEMANTIC_SCHEMA.items():
            score = _score_column(col_text, sample_text, examples)
            if score > best_score:
                best_score = score
                best_match = target

        recommendation = best_match if best_score >= 0.55 else "unknown"

        results.append({
            "original_column": str(col),
            "predicted_meaning": recommendation,
            "confidence": round(float(best_score), 3),
            "industry_relevance": "construction" if recommendation in CONSTRUCTION_SCHEMA else "general",
            "sample_values": sample_values
        })

    return pd.DataFrame(results)
