import spacy
from fuzzywuzzy import fuzz
import pandas as pd
import os
import json

# -------------------------------
# Load NLP model
nlp = spacy.load("en_core_web_sm")

# -------------------------------
# Skill list with synonyms
skills = {
    "Python": ["python", "python3"],
    "SQL": ["sql", "postgresql", "mysql"],
    "Power BI": ["power bi", "powerbi"],
    "Machine Learning": ["machine learning", "ml", "ai"],
    "Generative AI": ["generative ai", "gpt", "llm", "copilot", "langchain"]
}

# -------------------------------
# Paths
RESUME_PATH = os.path.join("..", "data", "resume.txt")
JD_PATH = os.path.join("..", "data", "jd.txt")
OUTPUT_PATH = os.path.join("..", "output", "report.csv")

# -------------------------------
# Text cleaning function
def clean_text(text):
    doc = nlp(text.lower())
    return " ".join([token.lemma_ for token in doc if token.is_alpha and not token.is_stop])

# -------------------------------
# Read files
with open("data/resume.txt", "r", encoding="utf-8") as f:
    resume_text = f.read()

with open("data/jd.txt", "r", encoding="utf-8") as f:
    jd_text = f.read()

# -------------------------------
# Clean text
resume_clean = clean_text(resume_text)
jd_clean = clean_text(jd_text)

# -------------------------------
# Resume-JD similarity
similarity_score = fuzz.token_set_ratio(resume_clean, jd_clean)
print(f"Resume-JD similarity: {similarity_score:.2f}%")

# -------------------------------
# Skill matching
skill_scores = {}
for skill, synonyms in skills.items():
    score = 0
    for synonym in synonyms:
        score = max(score, fuzz.partial_ratio(synonym, resume_clean))
    skill_scores[skill] = score

print("Skill match scores:", skill_scores)

# -------------------------------
# Weighted overall score
# Assign weights if needed
overall_score = 0.6 * similarity_score + 0.4 * sum(skill_scores.values())/len(skill_scores)
print(f"Overall Score: {overall_score:.2f}%")

# -------------------------------
# Save report
df = pd.DataFrame({
    "Skill": list(skill_scores.keys()),
    "Match Score (%)": list(skill_scores.values())
})

df_summary = pd.DataFrame({
    "Metric": ["Resume-JD Similarity", "Overall Score"],
    "Score (%)": [similarity_score, overall_score]
})
#Save JSON
json_report = {
    "Resume-JD Similarity": similarity_score,
    "Overall Score": overall_score,
    "Skill Match Scores": skill_scores
}
with open("output/report.json", "w", encoding="utf-8") as f:
    json.dump(json_report, f, indent=4)

print("JSON report saved in output folder ✅")
# Save CSV
df.to_csv("output/skill_match_report.csv", index=False)
df_summary.to_csv("output/summary_report.csv", index=False)

print("Reports saved in output folder ✅")
