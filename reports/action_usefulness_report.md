# Recommendation Action-Usefulness Evaluation Report

**Evaluation Dataset:** `data/sample/action_rubric.csv` (`40` unique recommendations, `80` total reviewer ratings)  
**Overall Mean Usefulness Score:** **`16.29 / 20`** (**`81.4%`**, SD = `1.36`)

> **Critical Distinction — Subjective Usefulness vs. Measured Churn Reduction:**  
> Scores in this report measure **subjective human-reviewer usefulness** (relevance, specificity, feasibility, and perceived business impact). High usefulness ratings indicate that recommendations are sensible and operationally actionable for Customer Success teams—they are **not** evidence of measured churn reduction. Quantifying actual retention lift requires controlled real-world interventions (e.g., randomized holdout/A/B tests over subsequent renewal cycles).

---

## 1. Scores by Evaluation Dimension (1–5 Scale)

| Dimension | Mean Score (/5) | Std Dev | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| Relevance | **4.26** | 0.63 | 3 | 5 |
| Specificity | **3.83** | 0.73 | 2 | 5 |
| Feasibility | **4.10** | 0.77 | 2 | 5 |
| Business Impact | **4.10** | 0.54 | 3 | 5 |

---

## 2. Comparison Across Recommendation Categories

| Category | Unique Items | Relevance | Specificity | Feasibility | Business Impact | Mean Total (/20) | Usefulness (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Billing | 6 | 4.17 | 4.25 | 4.67 | 4.17 | **17.25** | **86.2%** |
| Support Escalation | 5 | 4.40 | 4.20 | 3.80 | 4.20 | **16.60** | **83.0%** |
| Account Health | 6 | 4.17 | 3.67 | 4.17 | 4.33 | **16.33** | **81.7%** |
| Enablement | 6 | 4.33 | 3.83 | 4.08 | 4.00 | **16.25** | **81.2%** |
| Re-Engagement | 6 | 4.08 | 3.67 | 4.67 | 3.75 | **16.17** | **80.8%** |
| Executive Escalation | 6 | 4.42 | 4.00 | 3.08 | 4.50 | **16.00** | **80.0%** |
| Growth | 5 | 4.30 | 3.10 | 4.20 | 3.70 | **15.30** | **76.5%** |

---

## 3. Inter-Reviewer Agreement

Two independent reviewers (`Reviewer_A` and `Reviewer_B`) scored the same `40` recommendations:

- **Total Score Pearson Correlation (`r`):** `0.292`
- **Mean Absolute Difference (Total /20):** `1.23` points

| Dimension | Exact Agreement (%) | Within ±1 Point (%) | Quadratic Weighted Kappa |
| --- | ---: | ---: | ---: |
| Relevance | 62.5% | 100.0% | `0.528` |
| Specificity | 50.0% | 100.0% | `0.519` |
| Feasibility | 45.0% | 95.0% | `0.422` |
| Business Impact | 52.5% | 97.5% | `0.070` |

---

## 4. Key Takeaways & Evaluation Limitations

### Observed Strengths & Improvement Areas
- **Highest-scoring categories** (`Billing`, `Support Escalation`) benefit from concrete, unambiguous triggers (`payment_failures_90d`, `support_tickets_30d`) and clear owner teams.
- **Executive Escalation** scores high on relevance and perceived business impact, but lower on **feasibility** due to senior CSM bandwidth constraints.
- **Specificity** can be improved in future iterations by incorporating account-level context (e.g., naming specific unused product modules or linking to actual support ticket topics).

### Evaluation Limitations
1. **Subjective Rubric Ratings Only:** Human rubric scores assess face validity and operational clarity, not empirical churn reduction.
2. **Baseline Demonstration Ratings:** The initial ratings in `data/sample/action_rubric.csv` are structured baseline evaluations designed for reproducibility; production teams should have real CSMs overwrite the rating columns and re-run `python -m src.evaluation.action_evaluation`.
3. **Synthetic Account Context:** Recommendations were evaluated on synthetic SaaS accounts lacking qualitative CRM notes, contract renewal dates, or stakeholder relationships.
4. **Equal Dimension Weighting:** Total score (`/20`) weights all four dimensions equally; organizations with tight CSM headcount may choose to weight `feasibility` more heavily.

---

## 5. Generated Visualizations (`reports/figures/`)

- `action_usefulness_by_dimension.png` (by dimension)
- `action_usefulness_by_category.png` (by category)
- `action_reviewer_agreement.png` (reviewer agreement)
