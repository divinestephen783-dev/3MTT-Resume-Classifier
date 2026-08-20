import pandas as pd

people = pd.read_csv("data/01_people.csv")
abilities = pd.read_csv("data/02_abilities.csv")
education = pd.read_csv("data/03_education.csv")
experience = pd.read_csv("data/04_experience.csv")
person_skills = pd.read_csv("data/05_person_skills.csv")
skills = pd.read_csv("data/06_skills.csv")

datasets ={ "PEOPLE": people,
    "ABILITIES": abilities,
    "EDUCATION": education,
    "EXPERIENCE": experience,
    "PERSON SKILLS": person_skills,
    "SKILLS": skills}

for name, df in datasets.items():
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nFirst 3 rows:")
    print(df.head(3))