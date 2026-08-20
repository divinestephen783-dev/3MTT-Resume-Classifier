import joblib
import re


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = joblib.load("models/resume_classifier.joblib")

print("\nRESUME CLASSIFIER LOADED SUCCESSFULLY")


# ==========================================
# DATABASE ADMINISTRATOR SKILLS
# ==========================================

skill_keywords = {
    "SQL": ["sql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "Oracle": ["oracle database", "oracle"],
    "Database Administration": [
        "database administration",
        "database administrator",
        "database management",
        "dba"
    ],
    "Database Design": [
        "database design",
        "database architecture"
    ],
    "Backup and Recovery": [
        "backup",
        "recovery",
        "backup and recovery"
    ],
    "Performance Tuning": [
        "performance tuning",
        "query optimization",
        "query optimisation",
        "performance optimization",
        "performance optimisation"
    ],
    "Database Security": [
        "database security",
        "database access",
        "access control"
    ],
    "Data Migration": [
        "data migration",
        "database migration"
    ],
    "Replication": [
        "replication",
        "database replication"
    ],
    "Linux": [
        "linux",
        "unix"
    ],
    "Cloud Computing": [
        "cloud computing",
        "cloud",
        "aws",
        "azure",
        "google cloud"
    ],
    "Python": [
        "python"
    ],
    "Power BI": [
        "power bi"
    ],
    "Excel": [
        "excel",
        "microsoft excel"
    ]
}


# ==========================================
# ENTER RESUME
# ==========================================

print("\nPaste the resume text below.")
print("When you finish pasting the resume, type END on a new line and press Enter.\n")

resume_lines = []

while True:
    line = input()

    if line.strip() == "END":
        break

    resume_lines.append(line)

resume_text = "\n".join(resume_lines)


# ==========================================
# MACHINE LEARNING PREDICTION
# ==========================================

prediction = model.predict([resume_text])[0]

probabilities = model.predict_proba([resume_text])[0]


# Find probability belonging to FIT = 1

fit_index = list(model.classes_).index(1)

fit_score = probabilities[fit_index] * 100


# ==========================================
# CONVERT PREDICTION TO TEXT
# ==========================================

if prediction == 1:
    result = "FIT"
else:
    result = "NOT FIT"


# ==========================================
# SKILL MATCHING
# ==========================================

resume_lower = resume_text.lower()

matched_skills = []
missing_skills = []


for skill, keywords in skill_keywords.items():

    found = False

    for keyword in keywords:

        # Search for the keyword inside the resume
        if re.search(r"\b" + re.escape(keyword) + r"\b", resume_lower):
            found = True
            break

    if found:
        matched_skills.append(skill)
    else:
        missing_skills.append(skill)


# ==========================================
# SKILL MATCH PERCENTAGE
# ==========================================

total_skills = len(skill_keywords)

if total_skills > 0:
    skill_match_score = (
        len(matched_skills) / total_skills
    ) * 100
else:
    skill_match_score = 0


# ==========================================
# RECOMMENDATIONS
# ==========================================

recommendations = []


if missing_skills:
    recommendations.append(
        "Consider adding relevant missing skills such as: "
        + ", ".join(missing_skills[:5])
        + ". Only include skills you genuinely have."
    )


recommendations.append(
    "Add specific examples of your experience instead of only listing skills."
)


recommendations.append(
    "Use measurable achievements where possible, such as "
    "the number of databases managed, users supported, "
    "systems improved, or downtime reduced."
)


recommendations.append(
    "Keep the resume focused on the requirements of the "
    "Database Administrator role."
)


# ==========================================
# DISPLAY RESULT
# ==========================================

print("\n" + "=" * 50)
print("RESUME SCREENING RESULT")
print("=" * 50)

print(f"Prediction: {result}")
print(f"Fit Score: {fit_score:.2f}%")

print("\n" + "-" * 50)
print("SKILL ANALYSIS")
print("-" * 50)

print(f"Skill Match Score: {skill_match_score:.2f}%")


print("\nMatched Skills:")

if matched_skills:

    for skill in matched_skills:
        print(f"- {skill}")

else:
    print("- No matching skills found")


print("\nMissing Skills:")

if missing_skills:

    for skill in missing_skills[:10]:
        print(f"- {skill}")

else:
    print("- No major missing skills detected")


print("\n" + "-" * 50)
print("RECOMMENDATIONS")
print("-" * 50)

for recommendation in recommendations:
    print(f"- {recommendation}")


print("\n" + "=" * 50)