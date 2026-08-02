# 🤖 AI Job Market Impact (2010–2025) — Analytics & Modeling

A full data science project on a 5,000-posting synthetic AI-era job market
dataset: cleaning (with two real data-quality findings surfaced, not hidden),
deep EDA, advanced KPIs, unsupervised learning, association rule mining,
classification modeling with a full imbalance/overfitting playbook, and a
dynamic, sectioned Streamlit dashboard.

**Live components**
- `notebook/AI_Job_Market_Analysis.ipynb` — the full analysis, Colab-ready
- `app.py` — the Streamlit dashboard
- `data/` — cleaned dataset + every artifact the dashboard reads

---

## 1. Project structure

```
.
├── app.py                                      # Streamlit dashboard (8 sections)
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── ai_jobs_raw.csv                         # raw source data (5,000 rows, untouched)
│   ├── ai_jobs_cleaned_enriched.csv            # cleaned + KPIs + cluster/PCA columns
│   ├── kpi_ai_skill_premium_by_industry.csv    # AI skill premium %, by industry
│   ├── kpi_high_risk_share_by_industry.csv     # high-automation-risk share %, by industry
│   ├── kpi_ai_adoption_trend.csv               # AI intensity trend, by industry & year
│   ├── kpi_salary_by_country.csv               # avg salary & posting count, by country
│   ├── model_results_baseline.csv              # 80/20 split metrics, 8 algorithms, unweighted
│   ├── model_results_imbalance_comparison.csv  # unweighted vs class-weighted, side by side
│   ├── class_weighting_recall_lift.csv         # recall change per algorithm from weighting alone
│   ├── model_results_tuned.csv                 # GridSearchCV (5-fold CV, F1-scored) tuned metrics
│   ├── model_results_tuned_with_params.csv     # same, plus best_params per model
│   ├── threshold_tuning_comparison.csv         # default vs F1-optimal decision threshold
│   ├── team_vs_individual_comparison.csv       # full (w/ region) vs role/skill-only feature set
│   ├── overfitting_diagnostic.csv              # resubstitution vs honest out-of-fold train accuracy
│   ├── roc_curve_data_baseline.csv / _tuned.csv
│   ├── confusion_matrix_data_baseline.csv / _tuned.csv
│   ├── feature_importance.csv / _individual_only.csv
│   └── association_rules.csv                   # Apriori rules (lift ≥ 1.3, confidence ≥ 0.5)
└── notebook/
    └── AI_Job_Market_Analysis.ipynb
```

---

## 2. Run the dashboard locally

```bash
git clone <your-repo-url>
cd <repo-name>
pip install -r requirements.txt
streamlit run app.py
```

### Dashboard sections (sidebar navigation — each section has its own **local** filters only)

| Section | Chart types used |
|---|---|
| 🏠 Overview | KPI cards, bar chart, sunburst |
| 💼 Job & Company Demographics | bar chart, box plot, sunburst |
| 📊 Advanced KPIs | bar chart, scatter plot, line chart |
| 🌍 Geography Insights | bar chart, line chart, **Sankey diagram** |
| 🧩 Job Archetypes (Clustering) | scatter (PCA), grouped bar, stacked bar |
| 🔗 Association Rules | horizontal bar, data table |
| 🤖 Classification Model Results | grouped bar, **line chart (ROC)**, heatmap (confusion matrix), bar (feature importance) |
| 🎯 Model Improvements | bar (recall lift, overfitting diagnostic), grouped bar (threshold & geography-effect comparisons) |

No donut charts, no dashboard-wide filter — every filter widget is scoped to
the section it appears in.

---

## 3. Run the notebook (Google Colab)

1. Open [Google Colab](https://colab.research.google.com/) → File → Upload notebook → select `notebook/AI_Job_Market_Analysis.ipynb`
2. Upload `data/ai_jobs_raw.csv` to the Colab session
3. Runtime → Run all

The notebook: imports & inspects the raw data → **surfaces two real
data-quality findings before cleaning** (see §4) → cleans without deleting
rows → computes advanced KPIs → full EDA → K-Means + PCA (validated against
the dataset's own pre-existing text-embedding cluster labels) → Apriori
association rules → 8 classifiers on an 80/20 stratified split → GridSearchCV
tuning with class-weighting and regularization in the search space → decision-
threshold tuning → an honest out-of-fold overfitting diagnostic → a "geography
vs. role/skill" effect isolation → feature importance → insights summary.

---

## 4. Data-quality findings (surfaced, not hidden)

Two things in this (synthetic) dataset are worth knowing before trusting any
model built on it:

- **`reskilling_required` is a 100% exact duplicate of `ai_mentioned`** —
  dropped as redundant.
- **`automation_risk_score` is near-deterministic from `ai_mentioned`** —
  correlation −0.875 with `ai_intensity_score`, and completely
  non-overlapping value ranges by `ai_mentioned` (0.1–0.4 vs 0.6–0.9, zero
  overlap). Kept for EDA/KPIs, but never used as a target or alongside
  `ai_mentioned` without acknowledging the multicollinearity.
- **`ai_job_displacement_risk` carries essentially no signal** — its group
  means are nearly identical across every other numeric column, consistent
  with random assignment. Excluded from modeling features.

---

## 5. Modeling approach & why

**Target:** `is_high_salary` — is a posting in the top quartile (≥ $81,812) of
salary? Chosen because it's a genuinely useful, non-trivial question — unlike
`automation_risk_score`, it isn't a near-deterministic function of any single
input column.

**Two feature sets compared throughout** (parallel to a "team vs. individual
skill" question): **Full** (includes `region`) vs. **Individual** (role,
industry, seniority, AI-exposure — no geography). Removing `region` drops
ROC-AUC from 0.990 to 0.819 and F1 from 0.90 to 0.54 — **geography is the
dominant driver of salary tier in this dataset**, well ahead of role or AI-skill profile.

**Full playbook applied**: class-weighting (measured alone before other
tuning), GridSearchCV (5-fold CV, F1-scored, weighting included in the search
space), decision-threshold tuning (F1-optimal cutoff found via
cross-validated training-set probabilities only), and an honest
out-of-fold vs. resubstitution overfitting diagnostic.

**Result**: best model (tuned Logistic Regression) reaches Test Accuracy
0.950, F1 0.901, ROC-AUC 0.990, with OOF overfitting gaps near zero across
every algorithm.

---

## 6. Key insights

- All 5,000 postings preserved; only one fully redundant column dropped.
- **AI Skill Premium is highest in traditionally non-tech industries**
  (Government 65.6%, Retail 65.0%, Agriculture 60.8%) and lowest in Tech
  (47.2%) — AI skills carry the largest relative premium precisely where
  they're scarcest.
- K-Means picked **k=2** as statistically optimal — mostly re-deriving the
  `ai_mentioned` split rather than revealing a richer archetype structure.
  Reported honestly rather than forcing a more "interesting" k.
- **Geography dominates salary tier** far more than role, seniority, or
  AI-skill exposure (see §5).
- Clustering on numeric KPIs found essentially no relationship (Adjusted Rand
  Index ≈ 0) to the dataset's own pre-existing text-embedding-based cluster
  labels — expected, since they were built from different information (job
  descriptions vs. numeric KPIs), and a useful sanity check either way.

---

## 7. Pushing this repo to GitHub

```bash
git init
git add .
git commit -m "Initial commit: AI Job Market analytics — cleaning, ML notebook, Streamlit dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

---

## 8. Data source

Synthetic dataset (schema modeled on Kaggle's "AI Impact on Job Market
2024–2030" style datasets, itself generated using realistic modeling of
public job data patterns — U.S. BLS, OECD, McKinsey, WEF reports). It mimics
real-world structure but does not represent actual companies, postings, or
individuals — treat findings as illustrative of the analysis pipeline, not as
real labor-market conclusions, without validation against real data.
