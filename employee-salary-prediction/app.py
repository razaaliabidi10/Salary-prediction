 import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="Developer Salary Predictor", page_icon="💼", layout="wide")


@st.cache_resource
def load_models():
    return (joblib.load(ROOT / "models/salary_model.joblib"),
            joblib.load(ROOT / "models/range_models.joblib"),
            joblib.load(ROOT / "models/all_models.joblib"))


@st.cache_data
def load_tables():
    meta = json.loads((ROOT / "models/metadata.json").read_text())
    data = pd.read_csv(ROOT / "data/processed/salary_clean.csv")
    results = pd.read_csv(ROOT / "reports/model_comparison.csv")
    tuning = pd.read_csv(ROOT / "reports/tuning_before_after.csv")
    return meta, data, results, tuning


final_model, range_models, all_models = load_models()
meta, data, results, tuning = load_tables()


def choice(label, key, default):
    values = [v for v in meta["options"][key] if v not in ("Unknown", "Prefer not to say")]
    return st.selectbox(label, values, index=values.index(default) if default in values else 0)


def image(name, caption):
    st.image(str(ROOT / "images" / f"{name}.png"), caption=caption)


st.title("Developer Salary Predictor")
st.write("Estimate the yearly salary of a professional software developer, "
         "based on the Stack Overflow Developer Survey 2024.")

predict_tab, data_tab, model_tab = st.tabs(["Predict salary", "Explore data", "Model performance"])

with predict_tab:
    with st.form("details"):
        left, right = st.columns(2)
        with left:
            country = choice("Country", "country", "United States of America")
            education = choice("Education", "education", next(v for v in meta["options"]["education"] if v.startswith("Bachelor")))
            job_role = choice("Job role", "job_role", "Developer, full-stack")
            company_size = choice("Company size", "company_size", "20 to 99 employees")
        with right:
            work_mode = choice("Work mode", "work_mode", "Remote")
            age_group = choice("Age group", "age_group", "25-34 years old")
            years_coding = st.number_input("Total years of coding", 0, 50, 6)
            years_professional = st.number_input("Years of professional coding", 0, 50, 3)
        model_names = [meta["model_name"]] + [n for n in all_models if n != meta["model_name"]]
        model_name = st.selectbox("Model", model_names, help="The first model is the best one in cross-validation.")
        submitted = st.form_submit_button("Predict salary", type="primary")

    if submitted and years_professional > years_coding:
        st.error("Professional years cannot be more than total coding years. Change one of them.")
    elif submitted:
        person = pd.DataFrame([{
            "years_coding": years_coding, "years_professional": years_professional,
            "extra_coding_years": years_coding - years_professional, "country": country,
            "education": education, "job_role": job_role, "company_size": company_size,
            "work_mode": work_mode, "age_group": age_group,
        }])[meta["features"]]
        model = final_model if model_name == meta["model_name"] else all_models[model_name]
        estimate = float(model.predict(person)[0])
        low = min(float(range_models["low"].predict(person)[0]), estimate)
        high = max(float(range_models["high"].predict(person)[0]), estimate)

        a, b, c = st.columns(3)
        a.metric("Estimated yearly salary", f"${estimate:,.0f}")
        b.metric("Estimated monthly", f"${estimate / 12:,.0f}")
        c.metric("Likely range", f"${low:,.0f} to ${high:,.0f}")
        st.caption(f"The range held the real salary for {meta['range_coverage']:.0%} of test developers.")

        if country == "Other":
            st.warning("Countries with few responses are grouped together, so treat this estimate with care.")
        else:
            peers = data[data.country == country]
            same_role = peers[peers.job_role == job_role]
            st.subheader(f"How this compares in {country}")
            x, y, z = st.columns(3)
            x.metric("Country median", f"${peers.salary_usd.median():,.0f}")
            y.metric("Median for this role",
                     f"${same_role.salary_usd.median():,.0f}" if len(same_role) >= 10 else "Too few responses")
            z.metric("Responses from this country", f"{len(peers):,}")
            st.write(f"The estimate is higher than {(peers.salary_usd < estimate).mean():.0%} "
                     "of the salaries reported in this country.")
            if len(peers) < 100:
                st.warning("This country has fewer than 100 responses, so the estimate is less reliable.")

with data_tab:
    a, b, c = st.columns(3)
    a.metric("Developers", f"{len(data):,}")
    b.metric("Countries", data.country.nunique())
    c.metric("Median salary", f"${data.salary_usd.median():,.0f}")
    selected = st.multiselect("Compare countries", sorted(data.country.unique()),
                              default=["United States of America", "Germany", "India", "Pakistan"])
    if selected:
        compare = data[data.country.isin(selected)].groupby("country").salary_usd.median()
        bars = alt.Chart(compare.reset_index()).mark_bar().encode(
            x=alt.X("salary_usd:Q", title="Median salary (USD)", axis=alt.Axis(format="$,.0f")),
            y=alt.Y("country:N", title=None, sort="-x", axis=alt.Axis(labelLimit=320)),
            tooltip=["country", alt.Tooltip("salary_usd:Q", format="$,.0f", title="Median salary")])
        st.altair_chart(bars)
    charts = {
        "Salary distribution": "01_salary_distribution", "Salary by country": "03_salary_by_country",
        "Experience trend": "05_experience_trend", "Salary by job role": "07_salary_by_job_role",
        "Salary by education": "08_salary_by_education", "Salary by company size": "09_salary_by_company_size",
        "Salary by work mode": "10_salary_by_work_mode", "Correlation heatmap": "13_correlation_heatmap",
    }
    picked = st.selectbox("Chart", list(charts))
    image(charts[picked], picked)

with model_tab:
    st.subheader("Model comparison on test data")
    st.dataframe(results.round(3), hide_index=True)
    st.subheader("Before and after tuning")
    st.dataframe(tuning.round(3), hide_index=True)
    image("15_model_comparison", "Error and R² for each model")
    image("16_error_analysis", "Where the final model is wrong")
    image("17_feature_importance", "What the final model relies on")
