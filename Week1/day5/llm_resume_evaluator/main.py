
from resume_parser import extract_resume_text
from evaluator import (
    extract_resume_data,
    extract_jd_data,
    match_resume_with_jd
)

# Extract resume
resume_text = extract_resume_text("resume.pdf")
resume_data = extract_resume_data(resume_text)

# Read job description
with open("job_description.txt", "r", encoding="utf-8") as file:
    jd_text = file.read()

# Extract job description
jd_data = extract_jd_data(jd_text)

# Match resume and job description
result = match_resume_with_jd(resume_data, jd_data)

# Display report
print("\n===== RESUME MATCH REPORT =====")

print("Candidate:", resume_data.candidate_name)
print("Job Role:", jd_data.job_title)

print("\nMatch Percentage:", result.match_percentage, "%")

print("\nMatched Skills:")
for skill in result.matched_skills:
    print("-", skill)

print("\nMissing Skills:")
for skill in result.missing_skills:
    print("-", skill)

print("\nRecommendations:")
for recommendation in result.recommendations:
    print("-", recommendation)
