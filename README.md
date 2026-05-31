# DataTrust AI

Enterprise-grade autonomous data reliability platform for messy business datasets, with construction as the first industry focus.

## Workflow

1. Upload Dataset
2. Scan Data Health
3. Review Plan & Risk Review Center
4. Clean & Audit
5. Validate & Export

## What is included

- Duplicate row detection
- Duplicate-content column detection through profiling patterns
- Missing value intelligence
- Lightweight schema intelligence
- Pattern intelligence
- Column intelligence
- Construction-aware dataset detection
- Construction governance rules
- Decision objects
- Risk Review Center
- Approval-based cleaner execution
- Audit timeline / cleaning log
- Trust Score
- CSV, Excel, and JSON exports

## Construction focus

DataTrust detects and protects construction-critical fields such as:

- Project IDs / job numbers
- Cost codes
- Vendors / contractors / subcontractors
- Invoices and financial amounts
- Change orders
- Labor hours
- Equipment records
- Materials and units of measure
- Safety incidents

High-risk construction actions are flagged and audited instead of blindly applied.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes

The intelligence layer is intentionally lightweight and Streamlit Cloud friendly. It does not require large embedding models or heavy ML dependencies.
