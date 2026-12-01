
import json

from jd_parser import ask_llm
from schemas import ResumeData, JobDescriptionData, MatchResult

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. CLEAN LLM JSON RESPONSE
# ==========================================

def clean_json_response(response):

    if not response or not response.strip():
        raise ValueError("LLM returned an empty response!")

    response = response.strip()

    if response.startswith("```"):
        response = response.replace("```json", "", 1)
        response = response.replace("```", "")

    return response.strip()


# ==========================================
# 2. EXTRACT RESUME INFORMATION
# ==========================================

def extract_resume_data(resume_text):

    if not resume_text.strip():
        raise ValueError("Resume text is empty!")

    prompt = f"""
    You are an expert resume analyzer.

    Extract:
    - candidate_name
    - skills
    - education
    - experience

    Return ONLY valid JSON.

    Format:
    {{
        "candidate_name": "Candidate name",
        "skills": ["Python", "SQL"],
        "education": "B.Tech",
        "experience": "Fresher"
    }}

    Resume:
    {resume_text}
    """

    response = ask_llm(prompt)

    print("\n===== RESUME RAW RESPONSE =====")
    print(response)

    response = clean_json_response(response)

    try:
        data = json.loads(response)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid Resume JSON: {e}")

    return ResumeData.model_validate(data)


# ==========================================
# 3. EXTRACT JOB DESCRIPTION INFORMATION
# ==========================================

def extract_jd_data(jd_text):

    if not jd_text.strip():
        raise ValueError("Job description file is empty!")

    prompt = f"""
    You are an expert recruitment analyst.

        Extract:
    - candidate_name
    - skills
    - education
    - experience

    Skill extraction rules:
    - Extract technical skills from the entire resume, including
      the skills section, projects, and experience.
    - Include programming languages, frameworks, libraries,
      tools, and technical concepts.
    - Include Machine Learning and Deep Learning if explicitly
      demonstrated or mentioned in the resume.
    - Include API development and REST APIs only if supported
      by the resume content.
    - Do not invent skills or infer expertise from unrelated tools.

    Return ONLY valid JSON.

    Rules:
    - Extract only information in the job description.
    - Do not invent skills.
    - If experience is missing, write "Not specified".
    - Return only valid JSON.

    Format:
    {{
        "job_title": "Python Developer",
        "required_skills": ["Python", "SQL"],
        "responsibilities": ["Develop applications"],
        "experience_required": "0-1 years"
    }}

    JOB DESCRIPTION:
    {jd_text}
    """

    response = ask_llm(prompt)

    print("\n===== JD RAW RESPONSE =====")
    print(repr(response))

    response = clean_json_response(response)

    try:
        data = json.loads(response)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JD JSON: {e}")

    return JobDescriptionData.model_validate(data)


# ==========================================
# 4. LOAD SEMANTIC MODEL
# ==========================================

semantic_model = SentenceTransformer("all-MiniLM-L6-v2")


# ==========================================
# 5. NORMALIZE SKILLS
# ==========================================

def normalize_skill(skill):

    skill = skill.lower().strip()

    aliases = {
        "git/github": "git",
        "github": "git",
        "ml": "machine learning",
        "rest apis": "rest api",
        "restful api": "rest api",
        "restful apis": "rest api",
        "problem-solving": "problem solving",
        "c++": "cpp",
        "c/c++": "cpp"
    }

    return aliases.get(skill, skill)


# ==========================================
# 6. RESUME AND JD MATCHING
# ==========================================

def match_resume_with_jd(resume_data, jd_data):

    resume_skills = [
        normalize_skill(skill)
        for skill in resume_data.skills
    ]

    required_skills = [
        normalize_skill(skill)
        for skill in jd_data.required_skills
    ]

    # Debug information
    print("\n===== DEBUG SKILLS =====")
    print("Resume skills:", resume_skills)
    print("Required skills:", required_skills)

    matched_skills = []
    missing_skills = []

    used_resume_skills = set()

    for required_skill in required_skills:

        # STEP 1: Exact matching
        exact_match = None

        for resume_skill in resume_skills:

            if (
                resume_skill == required_skill
                and resume_skill not in used_resume_skills
            ):
                exact_match = resume_skill
                break

        if exact_match:

            matched_skills.append(required_skill)
            used_resume_skills.add(exact_match)

            continue

        # STEP 2: Semantic matching
        available_skills = [
            skill for skill in resume_skills
            if skill not in used_resume_skills
        ]

        if not available_skills:
            missing_skills.append(required_skill)
            continue

        jd_embedding = semantic_model.encode(
            [required_skill]
        )

        resume_embeddings = semantic_model.encode(
            available_skills
        )

        similarities = cosine_similarity(
            jd_embedding,
            resume_embeddings
        )[0]

        best_index = similarities.argmax()
        best_score = similarities[best_index]

        print(
            f"{required_skill} similarity: "
            f"{best_score:.3f}"
        )

        if best_score >= 0.70:

            matched_skills.append(required_skill)

            used_resume_skills.add(
                available_skills[best_index]
            )

        else:
            missing_skills.append(required_skill)

    # STEP 3: Calculate match percentage
    total_skills = len(required_skills)

    if total_skills > 0:
        score = (
            len(matched_skills) / total_skills
        ) * 100
    else:
        score = 0

    # STEP 4: Generate recommendations
    recommendations = [
        f"Consider learning or improving {skill}"
        for skill in missing_skills
    ]

    # STEP 5: Create result
    result = MatchResult(
        match_percentage=round(score, 2),
        matched_skills=sorted(set(matched_skills)),
        missing_skills=sorted(set(missing_skills)),
        recommendations=recommendations
    )

    return result
