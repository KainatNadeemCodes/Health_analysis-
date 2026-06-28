"""
Blood Work Analysis — Streamlit App
Converted from blood_work_analysis.ipynb

Pipeline:
  Stage 1: Extract test values + HIGH/LOW/NORMAL status from a raw blood report
  Stage 2: Generate a plain-language health summary + Indian diet plan

Fix applied vs. the original notebook:
  The extraction prompt used `(blood_report)` (parentheses) instead of
  `{blood_report}` inside an f-string, so the report text was never actually
  inserted into the prompt — that's why the model said "report content is missing."
  This app uses proper f-string interpolation so the model receives the real data.
"""

import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI

st.set_page_config(page_title="Blood Work Analysis", page_icon="🩸", layout="wide")

# ---------- Sidebar: API key + settings ----------
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input(
        "Google AI (Gemini) API Key",
        type="password",
        help="Get one at https://aistudio.google.com/app/apikey. Not stored anywhere — only used for this session.",
    )
    model_name = st.selectbox(
        "Model",
        ["gemini-2.5-flash", "gemini-2.5-pro"],
        index=0,
    )
    st.divider()
    st.caption(
        "This tool does not replace professional medical advice. "
        "Always consult a doctor about your blood work results."
    )

st.title("🩸 Blood Work Analysis")
st.write(
    "Paste in a blood report (or upload a `.txt` file), and this app will "
    "extract the test values, flag anything outside the normal range, and "
    "generate a plain-language summary with an Indian diet plan."
)

# ---------- Input: paste text or upload file ----------
input_mode = st.radio("How would you like to provide the report?", ["Paste text", "Upload .txt file"], horizontal=True)

blood_report = ""
if input_mode == "Paste text":
    blood_report = st.text_area(
        "Blood report text",
        height=250,
        placeholder="Patient: Jane Doe, Age 35, Female\nDate: ...\n\nCOMPLETE BLOOD COUNT (CBC)\n--------------------------\nHemoglobin: 12.1 g/dL (Normal: 12.0–15.5)\n...",
    )
else:
    uploaded = st.file_uploader("Upload blood_work.txt", type=["txt"])
    if uploaded is not None:
        blood_report = uploaded.read().decode("utf-8", errors="replace")
        st.text_area("Preview", blood_report, height=200, disabled=True)

run = st.button("🔬 Analyze", type="primary", use_container_width=True)

# ---------- Helpers ----------
def get_llm(key: str, model: str):
    return ChatGoogleGenerativeAI(model=model, google_api_key=key)


def run_extraction(llm, report_text: str) -> str:
    extraction_prompt = f"""
You are a medical data extraction assistant.

From the blood report below, extract ALL test values and classify each one as HIGH, LOW or NORMAL based on the reference ranges provided in the report.

Format your response as:
- Test Name: value | Status: HIGH/LOW/NORMAL | Reference: range

Blood Report:
{report_text}
"""
    response = llm.invoke(extraction_prompt)
    return response.content if hasattr(response, "content") else response.text


def run_diet_plan(llm, extracted_values: str) -> str:
    diet_prompt = f"""
You are a clinical nutritionist specializing in Indian dietary habits.

Based on the blood work analysis below, write:
1: A short health summary of 4-5 lines explaining the patient's condition in simple language.
2: A short practical Indian diet plan having only two sections: (1) Foods to avoid (2) Foods to eat more of.
Do not include any other sections in the diet plan.

Blood Work Analysis:
{extracted_values}
"""
    response = llm.invoke(diet_prompt)
    return response.content if hasattr(response, "content") else response.text


# ---------- Run pipeline ----------
if run:
    if not api_key:
        st.error("Please enter your Google AI (Gemini) API key in the sidebar.")
    elif not blood_report.strip():
        st.error("Please paste or upload a blood report first.")
    else:
        try:
            llm = get_llm(api_key, model_name)
        except Exception as e:
            st.error(f"Could not initialize the model: {e}")
            st.stop()

        with st.spinner("Stage 1: Extracting test values..."):
            try:
                extracted_values = run_extraction(llm, blood_report)
            except Exception as e:
                st.error(f"Extraction failed: {e}")
                st.stop()

        st.subheader("📋 Stage 1: Extracted Values")
        st.markdown(extracted_values)

        st.divider()

        with st.spinner("Stage 2: Generating health summary & diet plan..."):
            try:
                diet_plan = run_diet_plan(llm, extracted_values)
            except Exception as e:
                st.error(f"Diet plan generation failed: {e}")
                st.stop()

        st.subheader("🥗 Stage 2: Health Summary & Diet Plan")
        st.markdown(diet_plan)

        st.divider()
        st.download_button(
            "⬇️ Download full analysis (.txt)",
            data=f"=== EXTRACTED VALUES ===\n{extracted_values}\n\n=== HEALTH SUMMARY & DIET PLAN ===\n{diet_plan}",
            file_name="blood_work_analysis.txt",
            mime="text/plain",
        )
