import pandas as pd

# Load the dataset files
people = pd.read_csv("data/01_people.csv")
education = pd.read_csv("data/03_education.csv")
experience = pd.read_csv("data/04_experience.csv")
person_skills = pd.read_csv("data/05_person_skills.csv")
abilities = pd.read_csv("data/02_abilities.csv")

print("All datasets loaded successfully!")

# Combine education and experience using person_id
education_summary = (
    education.groupby("person_id")["program"]
    .apply(lambda x: " | ".join(x.dropna().astype(str)))
    .reset_index()
)

experience_summary = (
    experience.groupby("person_id")["title"]
    .apply(lambda x: " | ".join(x.dropna().astype(str)))
    .reset_index()
)

print("\nEducation summary:")
print(education_summary.head())

print("\nExperience summary:")
print(experience_summary.head())

# Combine skills for each person
skills_summary = (
    person_skills.groupby("person_id")["skill"]
    .apply(lambda x: " | ".join(x.dropna().astype(str)))
    .reset_index()
)

# Combine abilities for each person
abilities_summary = (
    abilities.groupby("person_id")["ability"]
    .apply(lambda x: " | ".join(x.dropna().astype(str)))
    .reset_index()
)

print("\nSkills summary:")
print(skills_summary.head())

print("\nAbilities summary:")
print(abilities_summary.head())

# Start with all people
profiles = people[["person_id"]].copy()

# Add education
profiles = profiles.merge(
    education_summary,
    on="person_id",
    how="left"
)

# Add experience
profiles = profiles.merge(
    experience_summary,
    on="person_id",
    how="left"
)

# Add skills
profiles = profiles.merge(
    skills_summary,
    on="person_id",
    how="left"
)

# Add abilities
profiles = profiles.merge(
    abilities_summary,
    on="person_id",
    how="left"
)

print("\nCOMBINED PROFILES")
print(profiles.shape)
print(profiles.head())

print("\nTOP JOB TITLES")

print(
    profiles["title"]
    .value_counts()
    .head(30)
)

# Save the combined profiles
profiles.to_csv("data/combined_profiles.csv", index=False)

print("\nCombined profiles saved successfully!")