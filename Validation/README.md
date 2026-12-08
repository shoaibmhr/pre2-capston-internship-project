# Validation

Read-only checks on the cleaned dataset (`Clean_Data/clean_data.csv`). Nothing here modifies pipeline data.

| File | Purpose |
|---|---|
| `validate_clean.py` | Main validation: row reconciliation, ids/URLs, required fields, dates, duplicates, text hygiene, leftover boilerplate, sample records. Run: `python Validation\validate_clean.py` |
| `diagnose_clean.py`, `diagnose_clean2.py` | Diagnostics used to investigate failed checks (tag pages, repeated headlines, mojibake, removed records) |
| `scrape_audit.py` | Audit of the raw scraped data (before cleaning) |
| `results/validation.json` | Result of the last validation run (each check: count and OK/CHECK) |
| `results/validation_samples.txt` | Random sample articles per source for manual inspection |
| `history/` | One-off patch scripts that produced cleaning rules v2 and v3 (already applied to `Data_Clean/`; kept for traceability, not to be re-run) |

Known, accepted CHECKs: recurring column titles (e.g. "Past in perspective"), ~70 Tribune records whose truncated title differs from the first content line, and a few articles with numbers or Arabic quotations.
