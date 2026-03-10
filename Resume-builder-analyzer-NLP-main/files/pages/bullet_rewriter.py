import streamlit as st
import os
import google.generativeai as genai
from dotenv import load_dotenv
import re
import time

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

# Configure Gemini
if API_KEY:
    genai.configure(api_key=API_KEY)

# ─── Helpers ───────────────────────────────────────────────────────────────

WEAKNESS_PATTERNS = [
    (r'\b(responsible for|duties included|helped with|assisted with|worked on)\b', "vague responsibility language"),
    (r'\b(did|made|did some|handled)\b', "weak verb"),
    (r'^\s*[A-Z][a-z]+ (the|a|an) ', "starts with weak verb"),
]

STRENGTH_INDICATORS = [
    r'\b\d+[\%\+]?\b',           # numbers / percentages
    r'\$[\d,]+',                  # dollar amounts
    r'\b(increased|decreased|reduced|improved|grew|achieved|launched|led|built|designed|delivered|saved)\b',
]

def score_bullet(bullet: str) -> dict:
    """Score a bullet point on 0-100 and identify issues."""
    score = 50
    issues = []

    # Penalise weak patterns
    for pattern, label in WEAKNESS_PATTERNS:
        if re.search(pattern, bullet, re.IGNORECASE):
            score -= 15
            issues.append(label)

    # Reward strength indicators
    for pattern in STRENGTH_INDICATORS:
        if re.search(pattern, bullet, re.IGNORECASE):
            score += 15

    # Length check
    words = len(bullet.split())
    if words < 8:
        score -= 10
        issues.append("too short")
    elif words > 35:
        score -= 5
        issues.append("too long")

    return {"score": max(0, min(100, score)), "issues": issues}


def rewrite_bullet_with_ai(bullet: str, job_title: str, industry: str) -> str:
    """Use Gemini to rewrite a weak bullet point."""
    if not API_KEY:
        return "⚠️ No Gemini API key found. Add GEMINI_API_KEY to your .env file."

    prompt = f"""You are an expert resume writer. Rewrite the following resume bullet point to be stronger, more impactful, and ATS-friendly.

Rules:
- Start with a strong action verb (past tense)
- Include quantified results wherever plausible (add realistic estimates if none exist, e.g. "~20%", "team of 5")
- Keep it to 1–2 lines max
- Tailor it for a {job_title} role in the {industry} industry
- Do NOT add bullet symbols or numbering, just the text

Original bullet:
"{bullet}"

Return ONLY the rewritten bullet point. No explanation, no preamble."""

    try:
        model = genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content(prompt)
        return response.text.strip().strip('"')
    except Exception as e:
        return f"⚠️ AI rewrite failed: {str(e)}"


def generate_bullets_from_scratch(job_title: str, company: str, industry: str, responsibilities: str) -> list[str]:
    """Generate strong bullet points from a plain-text role description."""
    if not API_KEY:
        return ["⚠️ No Gemini API key found."]

    prompt = f"""You are an expert resume writer. Generate 5 strong, ATS-friendly resume bullet points for the following role.

Job Title: {job_title}
Company: {company}
Industry: {industry}
Responsibilities / context: {responsibilities}

Rules:
- Each bullet starts with a strong past-tense action verb
- Include quantified results (use realistic estimates if needed)
- Max 2 lines each
- No bullet symbols or numbering — just the text, one per line

Return exactly 5 bullet points, one per line, nothing else."""

    try:
        model = genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content(prompt)
        lines = [l.strip().lstrip("-•·* ") for l in response.text.strip().split("\n") if l.strip()]
        return lines[:5]
    except Exception as e:
        return [f"⚠️ Generation failed: {str(e)}"]


# ─── Colour helpers ─────────────────────────────────────────────────────────

def score_color(score: int) -> str:
    if score >= 70:
        return "🟢"
    elif score >= 45:
        return "🟡"
    return "🔴"


# ─── Main page ───────────────────────────────────────────────────────────────

def bullet_rewriter():
    st.title("✍️ AI Resume Bullet Point Rewriter")
    st.markdown(
        "Paste your existing bullet points to get instant scores and AI-powered rewrites, "
        "or generate brand-new bullets from a job description."
    )

    if not API_KEY:
        st.error("❌ GEMINI_API_KEY not found in your .env file. AI features won't work.")

    # ── Context inputs ──────────────────────────────────────────────────────
    with st.expander("⚙️ Set Context (helps AI tailor suggestions)", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            job_title = st.text_input("Target Job Title", "Software Engineer")
        with col2:
            industry = st.selectbox(
                "Industry",
                ["Technology", "Finance", "Healthcare", "Marketing", "Data Science",
                 "Education", "Consulting", "Engineering", "Sales", "Other"]
            )

    # ── Tabs ────────────────────────────────────────────────────────────────
    tab_rewrite, tab_generate = st.tabs(["🔄 Rewrite Existing Bullets", "✨ Generate New Bullets"])

    # ─── TAB 1: Rewrite ─────────────────────────────────────────────────────
    with tab_rewrite:
        st.subheader("Paste Your Bullet Points")
        st.caption("Enter one bullet point per line.")

        raw_input = st.text_area(
            "Your bullet points",
            placeholder="Responsible for managing the team\nHelped with data analysis tasks\nWorked on improving the website",
            height=160,
            label_visibility="collapsed"
        )

        if st.button("🔍 Analyse & Rewrite", type="primary", use_container_width=True, key="analyse_btn"):
            bullets = [b.strip().lstrip("-•·* ") for b in raw_input.strip().split("\n") if b.strip()]

            if not bullets:
                st.warning("Please enter at least one bullet point.")
            else:
                st.divider()
                st.subheader(f"Results — {len(bullets)} bullet{'s' if len(bullets) > 1 else ''}")

                for i, bullet in enumerate(bullets):
                    analysis = score_bullet(bullet)
                    sc = analysis["score"]
                    icon = score_color(sc)

                    with st.container(border=True):
                        col_score, col_orig = st.columns([1, 5])
                        col_score.metric("Score", f"{sc}/100", delta=None)
                        col_orig.markdown(f"**Original:** {bullet}")

                        if analysis["issues"]:
                            st.caption(f"⚠️ Issues detected: {', '.join(analysis['issues'])}")

                        # Auto-rewrite if score is below 70
                        if sc < 70:
                            with st.spinner(f"Rewriting bullet {i+1}..."):
                                rewritten = rewrite_bullet_with_ai(bullet, job_title, industry)
                                time.sleep(0.3)  # gentle rate limiting

                            new_score = score_bullet(rewritten)["score"]
                            delta = new_score - sc

                            st.markdown("**AI Rewrite:**")
                            st.success(rewritten)
                            st.caption(f"New score estimate: {new_score}/100 (+{delta} pts)")

                            # Copy button area
                            st.code(rewritten, language=None)
                        else:
                            st.success("✅ This bullet is already strong — no rewrite needed.")

    # ─── TAB 2: Generate ────────────────────────────────────────────────────
    with tab_generate:
        st.subheader("Generate Bullets from a Role Description")
        st.caption("Describe what you did in the role and let AI craft polished bullet points.")

        col1, col2 = st.columns(2)
        with col1:
            gen_title = st.text_input("Job Title", job_title, key="gen_title")
        with col2:
            gen_company = st.text_input("Company Name", "Acme Corp", key="gen_company")

        responsibilities = st.text_area(
            "What did you do in this role? (plain language is fine)",
            placeholder="I managed a team of developers, worked on the backend API, reduced loading times, and helped migrate the database to AWS.",
            height=130
        )

        if st.button("✨ Generate 5 Strong Bullets", type="primary", use_container_width=True, key="gen_btn"):
            if not responsibilities.strip():
                st.warning("Please describe the role first.")
            else:
                with st.spinner("Generating bullets..."):
                    bullets = generate_bullets_from_scratch(gen_title, gen_company, industry, responsibilities)

                st.divider()
                st.subheader("Generated Bullet Points")

                all_bullets_text = ""
                for bullet in bullets:
                    sc = score_bullet(bullet)["score"]
                    icon = score_color(sc)
                    with st.container(border=True):
                        cols = st.columns([1, 7])
                        cols[0].markdown(f"### {icon}")
                        cols[1].markdown(bullet)
                    all_bullets_text += f"• {bullet}\n"

                st.divider()
                st.markdown("**Copy all bullets:**")
                st.code(all_bullets_text.strip(), language=None)

                # Score summary
                scores = [score_bullet(b)["score"] for b in bullets]
                avg = sum(scores) / len(scores)
                st.metric("Average bullet score", f"{avg:.0f}/100")


if __name__ == "__main__":
    bullet_rewriter()