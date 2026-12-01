
from pydantic import BaseModel
from typing import List


class ResumeData(BaseModel):
    candidate_name: str
    skills: List[str]
    education: str
    experience: str
    
class JobDescriptionData(BaseModel):
    job_title: str
    required_skills: List[str]
    responsibilities: List[str]
    experience_required: str

class MatchResult(BaseModel):
    match_percentage: float
    matched_skills: List[str]
    missing_skills: List[str]
    recommendations: List[str]
