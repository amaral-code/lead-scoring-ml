# Lead scoring with ML, back into Salesforce · NovaTech

[![CI](https://github.com/amaral-code/lead-scoring-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/amaral-code/lead-scoring-ml/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/amaral-code/lead-scoring-ml)](https://github.com/amaral-code/lead-scoring-ml/releases)

[Português](README.md)

Which lead should a rep call first? A model gives each lead its chance of converting within 90 days and explains why in plain language. The score then goes into the [Salesforce CRM](https://github.com/amaral-code/crm-sales-cloud-b2b) (project 02). The leads are synthetic, from the [generator](https://github.com/amaral-code/novatech-data-generator) (01), and NovaTech is fictional. This is project 14 of the series.

## Explain it in 1 minute

1. **Problem:** 697 open leads and 15 reps. Without an order, a lead with a 10% chance gets the same call as one with 40%.
2. **Decision:**
   - a protocol committed before any model;
   - logistic regression, because it tied with XGBoost;
   - fixed band cut-offs;
   - the CRM gets today's chance, not the chance at entry.

   Alternatives and their costs are in [docs/decisoes.md](docs/decisoes.md).
3. **Engineering:**
   - a time split with a gap, 5 time folds, and a 2026 test set opened once;
   - SHAP with 3 reasons per lead;
   - Salesforce fields, a list view, a Flow and a Bulk API load. The load gets write permission only while it runs.
4. **Proof:**
   - 2026 test: AUC 0.716, and the top 20% hold 41.5% of conversions.
   - In the org: 697 of 697 leads written, and the Flow created 89 tasks with no duplicates.
5. **What went wrong:**
   - The CRM got the chance at entry, even for leads idle for 60 days. Leads that convert do so early, so the list promised 124 conversions when 36 is the real expectation.
   - With today's chance, the top 20% capture 69.0% of conversions instead of 42.5%.

## Where it fits

```mermaid
flowchart LR
    G["01 generator<br/>leads and signals"] --> T["training to 09/2025<br/>5 time folds"]
    T --> M["logistic<br/>+ SHAP"]
    M --> H["today's chance<br/>entry × days open"]
    H --> C["02 Salesforce CRM<br/>score, band, reasons"]
    C --> F["Flow: task<br/>for Hot leads"]
```

## What ran where

| Piece | Tool | Where | Why |
| --- | --- | --- | --- |
| Models | scikit-learn, XGBoost | local and CI | compared by the protocol's rule |
| Explanation | SHAP | local and CI | 3 reasons per lead |
| Today's chance | Bayes with the time-to-convert from training | local and CI | idle leads lose chance |
| Metadata | Salesforce DX | Developer Edition org | the score reaches the rep |
| Load | `sf` CLI (Bulk API) | local | 697 leads written |
| CI/CD | GitHub Actions | GitHub | tests, release on tag, test deploy |

## Results

| 2026 test, logistic regression | Value | 95% CI |
| --- | ---: | ---: |
| AUC | 0.716 | 0.686 to 0.746 |
| Conversions in top 20% | 41.5% | 37.5% to 45.9% |
| Brier | 0.144 | 0.134 to 0.154 |

**Idle leads lose chance.** Leads that convert do so early: the median is 17 days, and by day 60 only 1.6% of eventual converters are still open. The test uses 6 month-end snapshots of 2026, outside training, with 3,496 open leads and 200 later conversions:

| Score | AUC | Conversions in top 20% | Top 20% promise | Top 20% convert |
| --- | ---: | ---: | ---: | ---: |
| chance at entry (before) | 0.700 | 42.5% | 42.5% | 12.2% |
| today's chance (now) | 0.878 | 69.0% | 23.0% | 19.7% |

The open list is now 20 Hot, 42 Warm and 635 Cold leads, with 36 expected conversions.

## Failures and findings

| What happened | How it showed | What changed |
| --- | --- | --- |
| The CRM got the chance at entry, even for leads idle for 60 days | 6 snapshots of 2026; xfail test before the fix | today's chance; Hot from 89 to 20; expected conversions from 124 to 36 |
| XGBoost numbers differed between Windows and Linux | CI | report compared with a 0.002 tolerance |
| Reps could edit the score | project 02 review | edit permission removed |

## Limits

- **The org got today's chance on 11/12/2026:** 697 of 697 leads match the list (20 Hot), with no failures. **69 open tasks remain for leads that are no longer Hot:** the Flow creates a task when a lead turns Hot but never closes it.
- **Time to convert is assumed to be the same for every lead.** That holds in the generator; with real data, check it.
- **SHAP shows association, not cause.**
- **XGBoost numbers vary by OS.** The logistic regression's numbers are identical everywhere.

## How to use

```bash
pip install -r requirements.txt
pytest -q                                  # 16 tests
python -m scoring relatorio
python experimentos/leads_parados.py
python -m scoring carregar --org ALIAS
```

Runbook: [docs/runbook.md](docs/runbook.md).

## License

MIT
