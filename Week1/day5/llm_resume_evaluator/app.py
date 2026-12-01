import streamlit as st

st.set_page_config(
    page_title="AI Resume Evaluator",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Resume Evaluator")

st.write(
    "Upload your resume and compare it with a job description."
)

# Resume upload
resume_file = st.file_uploader(
    "Upload your Resume",
    type=["pdf", "docx"]
)

# Job description
jd_text = st.text_area(
    "Paste Job Description",
    height=200
)

# Evaluate button
if st.button("Evaluate Resume"):

    if resume_file is None:
        st.warning("Please upload your resume.")

    elif not jd_text.strip():
        st.warning("Please enter a job description.")

    else:
        st.success("Resume and Job Description received!")