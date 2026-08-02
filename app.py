"""
AI Job Market Impact (2010–2025) — Analytics Dashboard
Sectioned, local-filters-only Streamlit dashboard built on top of the cleaned
dataset and precomputed ML artifacts from notebook/AI_Job_Market_Analysis.ipynb
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ----------------------------------------------------------------------------
# PAGE CONFIG & THEME
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Job Market Impact — Analytics Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

INDIGO = "#312E81"
ELECTRIC_BLUE = "#3B82F6"
TEAL = "#0D9488"
CORAL = "#F97316"
GOLD = "#F59E0B"
CHALK = "#F8FAFC"
SLATE = "#1E293B"
VIOLET = "#7C3AED"

PALETTE = [INDIGO, ELECTRIC_BLUE, TEAL, CORAL, GOLD, VIOLET, "#DB2777", "#059669", "#0EA5E9"]

st.markdown(f"""
<style>
    .stApp {{ background-color: {CHALK}; }}
    section[data-testid="stSidebar"] {{ background-color: {SLATE}; }}
    section[data-testid="stSidebar"] * {{ color: {CHALK} !important; }}
    h1, h2, h3 {{ color: {INDIGO}; font-family: 'Segoe UI', sans-serif; }}
    div[data-testid="stMetric"] {{
        background: white; border-radius: 10px; padding: 12px 14px;
        border-left: 6px solid {ELECTRIC_BLUE}; box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    }}
    .section-note {{ color: #555; font-size: 0.92rem; }}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    plot_bgcolor="white", paper_bgcolor="white",
    font=dict(family="Segoe UI, Arial", color=SLATE),
    margin=dict(l=10, r=10, t=60, b=10),
)

# ----------------------------------------------------------------------------
# DATA LOADING (cached)
# ----------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"

@st.cache_data
def load_jobs():
    df = pd.read_csv(DATA_DIR / "ai_jobs_cleaned_enriched.csv")
    return df

@st.cache_data
def load_csv(name):
    return pd.read_csv(DATA_DIR / name)

df = load_jobs()
model_baseline = load_csv("model_results_baseline.csv")
model_tuned = load_csv("model_results_tuned_with_params.csv")
roc_baseline = load_csv("roc_curve_data_baseline.csv")
roc_tuned = load_csv("roc_curve_data_tuned.csv")
cm_baseline = load_csv("confusion_matrix_data_baseline.csv")
cm_tuned = load_csv("confusion_matrix_data_tuned.csv")
feat_imp = load_csv("feature_importance.csv")
feat_imp_indiv = load_csv("feature_importance_individual_only.csv")
rules = load_csv("association_rules.csv")
recall_lift = load_csv("class_weighting_recall_lift.csv")
threshold_comp = load_csv("threshold_tuning_comparison.csv")
geo_vs_indiv = load_csv("team_vs_individual_comparison.csv")
imbalance_comp = load_csv("model_results_imbalance_comparison.csv")
overfit_diag = load_csv("overfitting_diagnostic.csv")
kpi_premium = load_csv("kpi_ai_skill_premium_by_industry.csv")
kpi_risk = load_csv("kpi_high_risk_share_by_industry.csv")
kpi_trend = load_csv("kpi_ai_adoption_trend.csv")
kpi_country = load_csv("kpi_salary_by_country.csv")

# ----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------------------------------
st.sidebar.markdown("## 🤖 AI Job Market Impact")
st.sidebar.markdown("### 2010 – 2025")
st.sidebar.caption("5,000 job postings · 44 countries")
section = st.sidebar.radio(
    "Go to section",
    ["🏠 Overview", "💼 Job & Company Demographics", "📊 Advanced KPIs",
     "🌍 Geography Insights", "🧩 Job Archetypes (Clustering)", "🔗 Association Rules",
     "🤖 Classification Model Results", "🎯 Model Improvements"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.caption("Each section below has its own **local** filters — nothing here affects other sections.")
st.sidebar.markdown("---")
st.sidebar.caption("Dataset is synthetic (Kaggle: AI Impact on Job Market 2024–2030 style schema), "
                    "modeled on realistic BLS/OECD/WEF patterns.")

# ============================================================================
# SECTION 1 — OVERVIEW
# ============================================================================
if section == "🏠 Overview":
    st.title("AI Job Market Impact — Analytics Dashboard")
    st.markdown('<p class="section-note">Cleaning, KPIs, clustering, association rules, and classification '
                'modeling on 5,000 AI-era job postings (2010–2025), with an explicit look at how much of a '
                'job\'s salary tier comes from geography vs. the role itself.</p>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Postings", f"{len(df):,}")
    c2.metric("Countries", df["country"].nunique())
    c3.metric("Avg. Salary", f"${df['salary_usd'].mean()/1000:.1f}K")
    c4.metric("AI-Mentioning Postings", f"{df['ai_mentioned'].mean()*100:.1f}%")
    c5.metric("Avg. AI Intensity", f"{df['ai_intensity_score'].mean():.2f}")

    st.markdown("### Top 15 Highest-Paying Countries")
    top_n = st.slider("Number of countries to show", 5, 30, 15, key="ov_topn")
    top_c = kpi_country.sort_values("avg_salary_usd", ascending=False).head(top_n)
    fig = px.bar(top_c, x="avg_salary_usd", y="country", orientation="h", color="num_postings",
                 color_continuous_scale=[CHALK, INDIGO],
                 labels={"avg_salary_usd": "Average Salary (USD)", "country": "Country", "num_postings": "Postings"})
    fig.update_layout(**PLOTLY_LAYOUT, yaxis=dict(autorange="reversed"), height=520)
    st.plotly_chart(fig, width='stretch')

    st.markdown("### Region → Industry Composition")
    sb = df.groupby(["region", "industry"]).size().reset_index(name="postings")
    fig2 = px.sunburst(sb, path=["region", "industry"], values="postings",
                        color="region", color_discrete_sequence=PALETTE)
    fig2.update_layout(**PLOTLY_LAYOUT, height=520)
    st.plotly_chart(fig2, width='stretch')

# ============================================================================
# SECTION 2 — JOB & COMPANY DEMOGRAPHICS
# ============================================================================
elif section == "💼 Job & Company Demographics":
    st.title("Job & Company Demographics")
    industries = sorted(df["industry"].unique())
    sel_industry = st.multiselect("Filter by industry (local to this section)", industries, default=industries, key="demo_industry")
    d = df[df["industry"].isin(sel_industry)]
    st.caption(f"Showing {len(d):,} of {len(df):,} postings")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Postings by Job Title")
        jt = d["job_title"].value_counts().reset_index()
        jt.columns = ["job_title", "postings"]
        fig = px.bar(jt, x="postings", y="job_title", orientation="h", color="job_title",
                     color_discrete_sequence=PALETTE, labels={"postings": "Postings", "job_title": "Job Title"})
        fig.update_layout(**PLOTLY_LAYOUT, yaxis=dict(autorange="reversed"), showlegend=False, height=440)
        st.plotly_chart(fig, width='stretch')
    with col2:
        st.markdown("#### Salary by Seniority Level")
        fig = px.box(d, x="seniority_level", y="salary_usd", color="seniority_level", color_discrete_sequence=PALETTE,
                     labels={"salary_usd": "Salary (USD)", "seniority_level": "Seniority"})
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=440)
        st.plotly_chart(fig, width='stretch')

    st.markdown("#### Postings by Company Size")
    cs = d["company_size"].value_counts().reset_index()
    cs.columns = ["company_size", "postings"]
    fig = px.bar(cs, x="company_size", y="postings", color="company_size", color_discrete_sequence=PALETTE,
                 labels={"postings": "Postings", "company_size": "Company Size"})
    fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=380)
    st.plotly_chart(fig, width='stretch')

    st.markdown("#### Region → Seniority → Job Title")
    sb = d.groupby(["region", "seniority_level", "job_title"]).size().reset_index(name="postings")
    fig = px.sunburst(sb, path=["region", "seniority_level"], values="postings",
                       color="region", color_discrete_sequence=PALETTE)
    fig.update_layout(**PLOTLY_LAYOUT, height=560)
    st.plotly_chart(fig, width='stretch')

# ============================================================================
# SECTION 3 — ADVANCED KPIs
# ============================================================================
elif section == "📊 Advanced KPIs":
    st.title("Advanced KPIs")
    st.markdown('<p class="section-note">AI-era job market ratios: skill premiums, automation-risk exposure, '
                'and adoption trends over time.</p>', unsafe_allow_html=True)

    st.markdown("#### AI Skill Premium % by Industry")
    st.caption("(Avg. salary for AI-mentioning postings − avg. salary for non-AI postings) ÷ non-AI avg. × 100")
    fig = px.bar(kpi_premium.sort_values("ai_skill_premium_pct"), x="ai_skill_premium_pct", y="industry",
                 orientation="h", color="ai_skill_premium_pct", color_continuous_scale=[CHALK, TEAL],
                 labels={"ai_skill_premium_pct": "AI Skill Premium (%)", "industry": "Industry"})
    fig.update_layout(**PLOTLY_LAYOUT, height=420, coloraxis_showscale=False)
    st.plotly_chart(fig, width='stretch')

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### High-Automation-Risk Share % by Industry")
        fig = px.bar(kpi_risk.sort_values("high_risk_share_pct"), x="high_risk_share_pct", y="industry",
                     orientation="h", color="high_risk_share_pct", color_continuous_scale=[CHALK, CORAL],
                     labels={"high_risk_share_pct": "High-Risk Share (%)", "industry": "Industry"})
        fig.update_layout(**PLOTLY_LAYOUT, height=420, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')
    with col2:
        st.markdown("#### AI Intensity vs Automation Risk (per posting)")
        fig = px.scatter(df.sample(min(1500, len(df)), random_state=1), x="ai_intensity_score", y="automation_risk_score",
                          color="ai_mentioned", color_discrete_sequence=[CORAL, TEAL],
                          labels={"ai_intensity_score": "AI Intensity Score", "automation_risk_score": "Automation Risk Score"})
        fig.update_layout(**PLOTLY_LAYOUT, height=420)
        st.plotly_chart(fig, width='stretch')
    st.caption("Near-perfect negative relationship — in this dataset, automation risk is almost entirely "
               "determined by whether a posting mentions AI, not an independent signal (see notebook §2).")

    st.markdown("#### AI Adoption Intensity Trend by Industry")
    sel_industries_trend = st.multiselect("Industries to show (local to this section)",
                                           sorted(kpi_trend["industry"].unique()),
                                           default=["Tech", "Finance", "Healthcare"], key="kpi_trend_industries")
    trend_d = kpi_trend[kpi_trend["industry"].isin(sel_industries_trend)]
    fig = go.Figure()
    for i, ind in enumerate(sel_industries_trend):
        sub = trend_d[trend_d["industry"] == ind]
        fig.add_trace(go.Scatter(x=sub["posting_year"], y=sub["ai_intensity_score"], mode="lines+markers",
                                  name=ind, line=dict(color=PALETTE[i % len(PALETTE)], width=3)))
    fig.update_layout(**PLOTLY_LAYOUT, height=440, xaxis_title="Year", yaxis_title="Avg. AI Intensity Score")
    st.plotly_chart(fig, width='stretch')

    st.markdown("#### Salary per AI-Intensity Point — Top 15 Postings")
    top_ratio = df.nlargest(15, "salary_per_ai_intensity_point")[["job_title","country","salary_usd","ai_intensity_score","salary_per_ai_intensity_point"]]
    fig = px.bar(top_ratio, x="salary_per_ai_intensity_point", y="job_title", orientation="h", color="country",
                 color_discrete_sequence=PALETTE, labels={"salary_per_ai_intensity_point": "Salary per AI-Intensity Point", "job_title": "Job Title"})
    fig.update_layout(**PLOTLY_LAYOUT, yaxis=dict(autorange="reversed"), height=460)
    st.plotly_chart(fig, width='stretch')

# ============================================================================
# SECTION 4 — GEOGRAPHY INSIGHTS
# ============================================================================
elif section == "🌍 Geography Insights":
    st.title("Geography Insights")
    regions = sorted(df["region"].unique())
    sel_region = st.selectbox("Focus on a region (local to this section)", ["All"] + regions, key="geo_region")
    d = df if sel_region == "All" else df[df["region"] == sel_region]
    st.caption(f"Showing {len(d):,} of {len(df):,} postings")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Average Salary by Region")
        reg_sal = d.groupby("region")["salary_usd"].mean().reset_index().sort_values("salary_usd", ascending=False)
        fig = px.bar(reg_sal, x="salary_usd", y="region", orientation="h", color="region",
                     color_discrete_sequence=PALETTE, labels={"salary_usd": "Avg. Salary (USD)", "region": "Region"})
        fig.update_layout(**PLOTLY_LAYOUT, yaxis=dict(autorange="reversed"), showlegend=False, height=460)
        st.plotly_chart(fig, width='stretch')
    with col2:
        st.markdown("#### Salary Trend Over Time (Line Chart)")
        trend = d.groupby("posting_year")["salary_usd"].mean().reset_index()
        fig = px.line(trend, x="posting_year", y="salary_usd", markers=True, color_discrete_sequence=[ELECTRIC_BLUE],
                       labels={"posting_year": "Year", "salary_usd": "Avg. Salary (USD)"})
        fig.update_layout(**PLOTLY_LAYOUT, height=460)
        st.plotly_chart(fig, width='stretch')

    st.markdown("#### Job Flow: Region → Industry → Salary Tier")
    d2 = d.copy()
    d2["salary_tier"] = np.where(d2["is_high_salary"] == 1, "High Salary (Top 25%)", "Standard Salary")
    flow = d2.groupby(["region", "industry", "salary_tier"]).size().reset_index(name="count")
    top_industries = d2["industry"].value_counts().head(5).index.tolist()
    flow = flow[flow["industry"].isin(top_industries)]
    region_list = sorted(flow["region"].unique())
    industry_list = sorted(flow["industry"].unique())
    tier_list = sorted(flow["salary_tier"].unique())
    nodes = region_list + industry_list + tier_list
    node_idx = {n: i for i, n in enumerate(nodes)}
    src, tgt, val = [], [], []
    for _, r in flow.groupby(["region", "industry"])["count"].sum().reset_index().iterrows():
        src.append(node_idx[r["region"]]); tgt.append(node_idx[r["industry"]]); val.append(r["count"])
    for _, r in flow.groupby(["industry", "salary_tier"])["count"].sum().reset_index().iterrows():
        src.append(node_idx[r["industry"]]); tgt.append(node_idx[r["salary_tier"]]); val.append(r["count"])
    node_colors = ([INDIGO]*len(region_list)) + ([TEAL]*len(industry_list)) + ([CORAL, GOLD][:len(tier_list)])
    fig = go.Figure(go.Sankey(
        node=dict(label=nodes, pad=14, thickness=16, color=node_colors, line=dict(color="white", width=0.5)),
        link=dict(source=src, target=tgt, value=val, color="rgba(49,46,129,0.25)")
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=520)
    st.plotly_chart(fig, width='stretch')
    st.caption("Limited to the 5 largest industries for readability.")

# ============================================================================
# SECTION 5 — JOB ARCHETYPES (CLUSTERING)
# ============================================================================
elif section == "🧩 Job Archetypes (Clustering)":
    st.title("Job Archetypes — K-Means Clustering & PCA")
    st.markdown('<p class="section-note">Clustered on salary, AI intensity, automation risk, salary growth, and '
                'skill counts. The silhouette score picked <b>k=2</b> as statistically optimal — which turns out to '
                'largely re-derive the AI-mentioned split rather than a richer set of archetypes. Reported honestly '
                'rather than forcing a more "interesting" k.</p>', unsafe_allow_html=True)
    clusters = sorted(df["cluster"].unique())
    sel_clusters = st.multiselect("Filter clusters shown (local to this section)", clusters, default=clusters, key="clu_sel")
    d = df[df["cluster"].isin(sel_clusters)]

    st.markdown("#### PCA Projection Colored by Cluster")
    d_sample = d.sample(min(2000, len(d)), random_state=1)
    fig = px.scatter(d_sample, x="pca1", y="pca2", color=d_sample["cluster"].astype(str),
                      hover_data=["job_title", "industry", "salary_usd"],
                      color_discrete_sequence=PALETTE, labels={"color": "Cluster"})
    fig.update_layout(**PLOTLY_LAYOUT, height=520)
    st.plotly_chart(fig, width='stretch')

    st.markdown("#### Cluster Profiles — Average Feature Values")
    profile_cols = ["salary_usd", "ai_intensity_score", "automation_risk_score",
                     "salary_change_vs_prev_year_percent", "num_core_skills", "num_ai_skills"]
    prof = d.groupby("cluster")[profile_cols].mean().reset_index()
    prof_long = prof.melt(id_vars="cluster", var_name="feature", value_name="avg_value")
    fig = px.bar(prof_long, x="feature", y="avg_value", color=prof_long["cluster"].astype(str), barmode="group",
                 color_discrete_sequence=PALETTE, labels={"color": "Cluster"})
    fig.update_layout(**PLOTLY_LAYOUT, height=460, xaxis_tickangle=-20)
    st.plotly_chart(fig, width='stretch')

    st.markdown("#### Cluster Composition by Industry")
    comp = d.groupby(["cluster", "industry"]).size().reset_index(name="postings")
    fig = px.bar(comp, x="cluster", y="postings", color="industry", barmode="stack",
                 color_discrete_sequence=PALETTE, labels={"cluster": "Cluster"})
    fig.update_layout(**PLOTLY_LAYOUT, height=420)
    st.plotly_chart(fig, width='stretch')

# ============================================================================
# SECTION 6 — ASSOCIATION RULES
# ============================================================================
elif section == "🔗 Association Rules":
    st.title("Association Rule Mining")
    st.markdown('<p class="section-note">Rules mined via Apriori on binned traits (High/Low Salary, AI Intensity, '
                'Automation Risk, Salary Growth, Industry, Region, Seniority, Company Size). Lift > 1 means the '
                'traits co-occur more than random chance would predict.</p>', unsafe_allow_html=True)

    min_lift = st.slider("Minimum lift (local to this section)", 1.0, float(rules["lift"].max().round(2)), 1.3, 0.05, key="rules_lift")
    min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.5, 0.05, key="rules_conf")
    r = rules[(rules["lift"] >= min_lift) & (rules["confidence"] >= min_conf)].sort_values("lift", ascending=False).head(20)
    r["rule"] = r["antecedents"] + "  ⟶  " + r["consequents"]

    st.markdown(f"#### Top {len(r)} Rules by Lift")
    fig = px.bar(r, x="lift", y="rule", orientation="h", color="confidence",
                 color_continuous_scale=[CHALK, INDIGO],
                 labels={"lift": "Lift", "rule": "Rule (Antecedent ⟶ Consequent)"})
    fig.update_layout(**PLOTLY_LAYOUT, yaxis=dict(autorange="reversed"), height=max(420, len(r)*28))
    st.plotly_chart(fig, width='stretch')

    st.markdown("#### Full Rule Table")
    st.dataframe(r[["antecedents", "consequents", "support", "confidence", "lift"]]
                 .rename(columns={"antecedents": "If (Antecedent)", "consequents": "Then (Consequent)"})
                 .round(3), width='stretch', hide_index=True)

# ============================================================================
# SECTION 7 — CLASSIFICATION MODEL RESULTS
# ============================================================================
elif section == "🤖 Classification Model Results":
    st.title("Classification Model Results")
    st.markdown('<p class="section-note">Target: <b>is_high_salary</b> — is this posting in the top quartile of '
                'salary? 80/20 stratified split, 8 algorithms, then GridSearchCV (5-fold CV) tuning.</p>',
                unsafe_allow_html=True)

    view = st.radio("Model set (local to this section)", ["Baseline (80/20 split)", "Tuned (GridSearchCV, 5-fold CV)"],
                     horizontal=True, key="clf_view")
    if view.startswith("Baseline"):
        table, roc_data, cm_data = model_baseline, roc_baseline, cm_baseline
    else:
        table, roc_data, cm_data = model_tuned.drop(columns=["Best Params"]), roc_tuned, cm_tuned

    st.markdown("#### Metrics Table")
    st.dataframe(table.round(4).sort_values("ROC-AUC", ascending=False), width='stretch', hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Metric Comparison (Bar Chart)")
        metric_cols = [c for c in ["Train Accuracy","Test Accuracy","Precision","Recall","F1-Score","ROC-AUC"] if c in table.columns]
        metrics_long = table.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score")
        fig = px.bar(metrics_long, x="Model", y="Score", color="Metric", barmode="group", color_discrete_sequence=PALETTE)
        fig.update_layout(**PLOTLY_LAYOUT, height=460, xaxis_tickangle=-20)
        st.plotly_chart(fig, width='stretch')
    with col2:
        st.markdown("#### ROC Curve — All Algorithms")
        fig = go.Figure()
        for i, m in enumerate(roc_data["Model"].unique()):
            sub = roc_data[roc_data["Model"] == m]
            auc_val = sub["AUC"].iloc[0]
            fig.add_trace(go.Scatter(x=sub["fpr"], y=sub["tpr"], mode="lines", name=f"{m} (AUC={auc_val:.3f})",
                                      line=dict(color=PALETTE[i % len(PALETTE)], width=2.5)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Chance", line=dict(color="gray", dash="dash")))
        fig.update_layout(**PLOTLY_LAYOUT, height=460, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                           legend=dict(font=dict(size=10)))
        st.plotly_chart(fig, width='stretch')

    st.markdown("#### Confusion Matrices")
    sel_model = st.selectbox("Choose a model (local to this section)", cm_data["Model"].unique(), key="clf_cm_model")
    row = cm_data[cm_data["Model"] == sel_model].iloc[0]
    z = [[row["TN"], row["FP"]], [row["FN"], row["TP"]]]
    fig = px.imshow(z, text_auto=True, x=["Predicted: Not High-Salary", "Predicted: High-Salary"],
                     y=["Actual: Not High-Salary", "Actual: High-Salary"], color_continuous_scale=[CHALK, INDIGO])
    fig.update_layout(**PLOTLY_LAYOUT, height=420)
    st.plotly_chart(fig, width='stretch')

    if len(feat_imp) > 0:
        st.markdown("#### Feature Importance — Best Overall Model (by Test ROC-AUC)")
        fig = px.bar(feat_imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                     color="importance", color_continuous_scale=[CHALK, GOLD],
                     labels={"importance": "Importance", "feature": "Feature"})
        fig.update_layout(**PLOTLY_LAYOUT, height=460, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

# ============================================================================
# SECTION 8 — MODEL IMPROVEMENTS
# ============================================================================
elif section == "🎯 Model Improvements":
    st.title("Model Improvements — Imbalance, Thresholds, Overfitting & Geography Effect")
    st.markdown('<p class="section-note">Same improvement playbook validated on the earlier FIFA project, applied '
                'here: class-weighting, F1-scored GridSearchCV, decision-threshold tuning, an honest out-of-fold '
                'overfitting diagnostic, and an explicit geography-vs-role effect isolation.</p>', unsafe_allow_html=True)

    st.markdown("#### Fix 1 — Class-Weighting Alone: Recall Change per Algorithm")
    rl_sorted = recall_lift.sort_values("Recall_Lift", ascending=True)
    fig = px.bar(rl_sorted, x="Recall_Lift", y="Model", orientation="h",
                 color="Recall_Lift", color_continuous_scale=[CORAL, CHALK, TEAL],
                 labels={"Recall_Lift": "Recall Change (Balanced − Unweighted)", "Model": "Algorithm"})
    fig.update_layout(**PLOTLY_LAYOUT, height=420, coloraxis_showscale=False)
    st.plotly_chart(fig, width='stretch')
    st.caption("Recall gains here are modest across the board (max +0.06) — this target is easier to separate "
               "than the earlier FIFA example, so imbalance hurt less to begin with.")

    algo_choice = st.selectbox("Inspect unweighted vs balanced metrics for (local to this section)",
                                imbalance_comp["Model"].unique(), key="mi_algo")
    sub = imbalance_comp[imbalance_comp["Model"] == algo_choice]
    fig = px.bar(sub.melt(id_vars=["Model", "Weighting"], value_vars=["Precision", "Recall", "F1-Score"],
                           var_name="Metric", value_name="Score"),
                 x="Metric", y="Score", color="Weighting", barmode="group", color_discrete_sequence=[CORAL, TEAL])
    fig.update_layout(**PLOTLY_LAYOUT, height=380)
    st.plotly_chart(fig, width='stretch')

    st.markdown("#### Fix 2 — Was the High Train Accuracy Real Overfitting?")
    gap_long = overfit_diag.melt(id_vars="Model", value_vars=["Resubstitution Gap", "OOF Gap (honest)"],
                                  var_name="Diagnostic", value_name="Train − Test Gap")
    fig = go.Figure()
    for diagn, color in [("Resubstitution Gap", CORAL), ("OOF Gap (honest)", TEAL)]:
        s = gap_long[gap_long["Diagnostic"] == diagn]
        fig.add_trace(go.Bar(x=s["Model"], y=s["Train − Test Gap"], name=diagn, marker_color=color))
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(**PLOTLY_LAYOUT, height=440, barmode="group", xaxis_tickangle=-20, yaxis_title="Train − Test Accuracy Gap")
    st.plotly_chart(fig, width='stretch')
    st.caption("Gaps are small either way here — this dataset's relationships are clean enough that even "
               "resubstitution accuracy wasn't badly inflated, unlike the earlier FIFA project's KNN case.")

    st.markdown("#### Fix 3 — Decision-Threshold Tuning")
    fig = px.bar(threshold_comp.melt(id_vars="Threshold", value_vars=["Precision", "Recall", "F1-Score", "Accuracy"],
                                      var_name="Metric", value_name="Score"),
                 x="Metric", y="Score", color="Threshold", barmode="group", color_discrete_sequence=[ELECTRIC_BLUE, GOLD])
    fig.update_layout(**PLOTLY_LAYOUT, height=400)
    st.plotly_chart(fig, width='stretch')

    st.markdown("#### Geography vs Role/Skill — Isolating the Effect")
    st.markdown("Same best algorithm, retrained with vs. without `region`:")
    col1, col2 = st.columns([1.3, 1])
    with col1:
        fig = px.bar(geo_vs_indiv.melt(id_vars="Feature Set", value_vars=["Precision", "Recall", "F1-Score", "ROC-AUC"],
                                        var_name="Metric", value_name="Score"),
                     x="Metric", y="Score", color="Feature Set", barmode="group", color_discrete_sequence=[INDIGO, CORAL])
        fig.update_layout(**PLOTLY_LAYOUT, height=440, legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig, width='stretch')
    with col2:
        auc_full = geo_vs_indiv.iloc[0]["ROC-AUC"]
        auc_indiv = geo_vs_indiv.iloc[1]["ROC-AUC"]
        st.metric("Full-model ROC-AUC", f"{auc_full:.3f}")
        st.metric("Role/skill-only ROC-AUC", f"{auc_indiv:.3f}", delta=f"{auc_indiv-auc_full:.3f}")
        st.metric("F1-Score drop without region",
                  f"{geo_vs_indiv.iloc[1]['F1-Score']:.3f}", delta=f"{geo_vs_indiv.iloc[1]['F1-Score']-geo_vs_indiv.iloc[0]['F1-Score']:.3f}")
    st.caption("Region alone explains most of the model's predictive power — where a job is posted matters "
               "far more to its salary tier than the role, seniority, or AI-skill profile.")

    if len(feat_imp_indiv) > 0:
        st.markdown("#### Feature Importance — With vs Without Region")
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Full feature set (with region)")
            fig = px.bar(feat_imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                         color_discrete_sequence=[INDIGO])
            fig.update_layout(**PLOTLY_LAYOUT, height=420)
            st.plotly_chart(fig, width='stretch')
        with c2:
            st.caption("Role/skill only (no region)")
            fig = px.bar(feat_imp_indiv.sort_values("importance"), x="importance", y="feature", orientation="h",
                         color_discrete_sequence=[CORAL])
            fig.update_layout(**PLOTLY_LAYOUT, height=420)
            st.plotly_chart(fig, width='stretch')
