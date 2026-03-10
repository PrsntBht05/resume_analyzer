import streamlit as st
import requests
import os
import re
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

load_dotenv()

ADZUNA_APP_ID  = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_API_KEY = os.getenv("ADZUNA_API_KEY", "")

COUNTRY_CODES = {
    "United States": "us", "United Kingdom": "gb", "India": "in",
    "Canada": "ca", "Australia": "au", "Germany": "de",
    "France": "fr", "Singapore": "sg",
}

COMMON_SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "sql", "nosql", "mongodb", "postgresql", "mysql", "redis",
    "react", "angular", "vue", "node.js", "django", "flask", "fastapi", "spring",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ci/cd",
    "machine learning", "deep learning", "tensorflow", "pytorch", "scikit-learn",
    "data analysis", "pandas", "numpy", "tableau", "power bi",
    "git", "linux", "bash", "rest api", "graphql", "agile", "scrum",
    "communication", "leadership", "teamwork", "problem solving",
]

def extract_skills_from_text(text):
    text_lower = text.lower()
    return [s for s in COMMON_SKILLS if re.search(r'\b' + re.escape(s) + r'\b', text_lower)]

def fetch_jobs(query, location, country, results=20):
    if not ADZUNA_APP_ID or not ADZUNA_API_KEY:
        return []
    url = (
        f"https://api.adzuna.com/v1/api/jobs/{country}/search/1"
        f"?app_id={ADZUNA_APP_ID}&app_key={ADZUNA_API_KEY}"
        f"&results_per_page={results}&what={requests.utils.quote(query)}"
        f"&where={requests.utils.quote(location)}&content-type=application/json"
    )
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        return resp.json().get("results", [])
    except Exception as e:
        st.error(f"Adzuna API error: {e}")
        return []

def parse_job(raw):
    return {
        "title":       raw.get("title", "N/A"),
        "company":     raw.get("company", {}).get("display_name", "N/A"),
        "location":    raw.get("location", {}).get("display_name", "N/A"),
        "description": raw.get("description", ""),
        "salary_min":  raw.get("salary_min"),
        "salary_max":  raw.get("salary_max"),
        "url":         raw.get("redirect_url", "#"),
        "created":     raw.get("created", "")[:10],
    }

def compute_match_scores(user_profile, jobs):
    if not jobs:
        return []
    corpus = [user_profile] + [j["title"] + " " + j["description"] for j in jobs]
    try:
        vec = TfidfVectorizer(stop_words="english", max_features=5000)
        matrix = vec.fit_transform(corpus)
        sims = cosine_similarity(matrix[0:1], matrix[1:])[0]
        return [round(float(s) * 100, 1) for s in sims]
    except Exception:
        return [0.0] * len(jobs)

def skill_overlap(user_skills, job_text):
    job_skills = extract_skills_from_text(job_text)
    matched = [s for s in user_skills if s in job_skills]
    missing = [s for s in job_skills if s not in user_skills]
    return matched, missing

def salary_label(job):
    lo, hi = job.get("salary_min"), job.get("salary_max")
    if lo and hi:
        return f"${int(lo):,} - ${int(hi):,}"
    elif lo:
        return f"${int(lo):,}+"
    return "Not listed"

def match_badge(score):
    if score >= 60:
        return "Strong match"
    elif score >= 35:
        return "Partial match"
    return "Weak match"

def display_job_card(job, score, user_skills):
    matched, missing = skill_overlap(user_skills, job["description"])
    with st.container(border=True):
        col_info, col_score = st.columns([4, 1])
        with col_info:
            st.markdown(f"### {job['title']}")
            st.caption(f"Company: {job['company']}  |  Location: {job['location']}  |  Salary: {salary_label(job)}  |  Posted: {job['created']}")
        with col_score:
            st.metric("Match", f"{score}%")
            st.caption(match_badge(score))
        with st.expander("View details & skill breakdown"):
            desc = job["description"]
            st.write(desc[:600] + ("..." if len(desc) > 600 else ""))
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Your matching skills**")
                if matched:
                    for s in matched:
                        st.success(s)
                else:
                    st.info("No direct skill matches found")
            with c2:
                st.markdown("**Skills you may need**")
                if missing:
                    for s in missing[:8]:
                        st.warning(s)
                else:
                    st.success("No obvious skill gaps!")
            st.link_button("Apply on Adzuna", job["url"], use_container_width=True)

def _show_demo_mode():
    st.subheader("Demo - Sample Job Listings")
    demo_jobs = [
        {"title": "Senior Data Scientist",     "company": "Tech Innovations", "location": "Remote",        "salary_min": 120000, "salary_max": 150000, "description": "Python machine learning sql aws statistics deep learning", "url": "#", "created": "2026-03-05"},
        {"title": "Machine Learning Engineer", "company": "AI Solutions",     "location": "San Francisco", "salary_min": 130000, "salary_max": 160000, "description": "Python tensorflow pytorch docker mlops kubernetes",       "url": "#", "created": "2026-03-06"},
        {"title": "Data Analyst",              "company": "Analytics Pro",    "location": "New York",      "salary_min": 90000,  "salary_max": 110000, "description": "sql tableau pandas data visualization excel power bi",  "url": "#", "created": "2026-03-07"},
        {"title": "Backend Engineer",          "company": "StartupXYZ",       "location": "Austin TX",     "salary_min": 110000, "salary_max": 140000, "description": "Python django flask rest api postgresql docker aws",      "url": "#", "created": "2026-03-08"},
        {"title": "DevOps Engineer",           "company": "CloudCorp",        "location": "Remote",        "salary_min": 115000, "salary_max": 145000, "description": "aws azure docker kubernetes terraform ci/cd linux bash",  "url": "#", "created": "2026-03-09"},
    ]
    demo_skills = ["python", "machine learning", "sql", "aws"]
    scores = compute_match_scores(" ".join(demo_skills), demo_jobs)
    for job, score in zip(demo_jobs, scores):
        display_job_card(job, score, demo_skills)

def job_listings():
    st.title("Live Job Listings")
    st.markdown("Search real job postings and see how well they match your profile — powered by the **Adzuna Jobs API**.")

    if not ADZUNA_APP_ID or not ADZUNA_API_KEY:
        st.warning("Adzuna API keys not configured. Add ADZUNA_APP_ID and ADZUNA_API_KEY to your files/.env. Showing demo mode.")
        _show_demo_mode()
        return

    # ── Auto-fetch skills from resume session state ───────────────────────────
    resume_skills = []
    if "resume_data" in st.session_state:
        rd = st.session_state.resume_data
        if isinstance(rd.get("skills"), list) and rd["skills"]:
            resume_skills = [s.lower() for s in rd["skills"]]
        elif isinstance(rd.get("text"), str) and rd["text"].strip():
            resume_skills = extract_skills_from_text(rd["text"])

    default_skills = ", ".join(s.title() for s in resume_skills) if resume_skills else "Python, Machine Learning, SQL, AWS, Docker"

    # ── Your Profile ──────────────────────────────────────────────────────────
    with st.expander("Your Profile", expanded=True):
        if resume_skills:
            st.success(f"Auto-filled from your uploaded resume — {len(resume_skills)} skills detected. Edit below if needed.")
        else:
            st.info("No resume uploaded yet. Go to **Resume Analysis** page first to auto-fill your skills, or enter them manually below.")

        col1, col2 = st.columns(2)
        with col1:
            user_skills_raw = st.text_area("Your skills (comma-separated)", default_skills, height=80)
        with col2:
            experience_level = st.selectbox("Experience level", ["Any", "Entry Level", "Mid Level", "Senior", "Lead / Manager"])
            preferred_remote = st.checkbox("Remote / hybrid only", value=False)

    user_skills = [s.strip().lower() for s in user_skills_raw.split(",") if s.strip()]
    user_profile_text = " ".join(user_skills) + f" {experience_level}"

    # ── Search controls ───────────────────────────────────────────────────────
    st.subheader("Search")
    col1, col2, col3 = st.columns([3, 2, 1])
    with col1:
        query = st.text_input("Job title or keywords", "Data Scientist")
    with col2:
        location = st.text_input("Location", "New York")
    with col3:
        country_label = st.selectbox("Country", list(COUNTRY_CODES.keys()))
    country_code = COUNTRY_CODES[country_label]

    col_results, col_sort = st.columns(2)
    with col_results:
        num_results = st.slider("Max results", 5, 50, 20, step=5)
    with col_sort:
        sort_by = st.selectbox("Sort by", ["Match Score", "Salary (High to Low)", "Date (Newest)"])

    if st.button("Search Jobs", type="primary", use_container_width=True):
        with st.spinner("Fetching live jobs from Adzuna..."):
            raw_jobs = fetch_jobs(query, location, country_code, num_results)

        if not raw_jobs:
            st.error("No results returned. Check your search terms or API keys.")
            return

        jobs = [parse_job(r) for r in raw_jobs]

        if preferred_remote:
            filtered = [j for j in jobs if "remote" in j["location"].lower() or "remote" in j["description"].lower()]
            if filtered:
                jobs = filtered

        scores = compute_match_scores(user_profile_text, jobs)
        job_data = list(zip(jobs, scores))

        if sort_by == "Match Score":
            job_data.sort(key=lambda x: x[1], reverse=True)
        elif sort_by == "Salary (High to Low)":
            job_data.sort(key=lambda x: x[0].get("salary_max") or 0, reverse=True)
        else:
            job_data.sort(key=lambda x: x[0]["created"], reverse=True)

        # Summary
        st.divider()
        avg_score = sum(scores) / len(scores) if scores else 0
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Jobs found", len(jobs))
        m2.metric("Strong matches", sum(1 for s in scores if s >= 60))
        m3.metric("Best match", f"{max(scores) if scores else 0}%")
        m4.metric("Avg match", f"{avg_score:.1f}%")

        tab_cards, tab_table, tab_skills = st.tabs(["Job Cards", "Table View", "Skills Insights"])

        with tab_cards:
            for job, score in job_data:
                display_job_card(job, score, user_skills)

        with tab_table:
            df = pd.DataFrame([
                {"Title": j["title"], "Company": j["company"], "Location": j["location"],
                 "Salary": salary_label(j), "Match %": s, "Posted": j["created"], "Link": j["url"]}
                for j, s in job_data
            ])
            st.dataframe(df, column_config={"Link": st.column_config.LinkColumn("Apply")},
                         use_container_width=True, hide_index=True)

        with tab_skills:
            skill_counts = {}
            for j in jobs:
                for sk in extract_skills_from_text(j["description"]):
                    skill_counts[sk] = skill_counts.get(sk, 0) + 1

            if skill_counts:
                import plotly.express as px
                skill_df = pd.DataFrame(
                    sorted(skill_counts.items(), key=lambda x: -x[1]),
                    columns=["Skill", "Jobs mentioning"]
                ).head(15)
                fig = px.bar(skill_df, x="Jobs mentioning", y="Skill", orientation="h",
                             title="Top Skills in Search Results",
                             color="Jobs mentioning", color_continuous_scale="blues")
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig, use_container_width=True)

                gaps = sorted([s for s in skill_counts if s not in user_skills],
                              key=lambda s: -skill_counts[s])[:8]
                if gaps:
                    st.subheader("Your Top Skill Gaps")
                    cols = st.columns(4)
                    for i, sk in enumerate(gaps):
                        cols[i % 4].error(f"{sk}  ({skill_counts[sk]} jobs)")

if __name__ == "__main__":
    job_listings()