import pandas as pd

# Load our combined profiles
profiles = pd.read_csv("data/combined_profiles.csv")

print("DATA LOADED SUCCESSFULLY")
print("Shape:", profiles.shape)

print("\nCOLUMNS:")
print(profiles.columns.tolist())

print("\nFIRST 5 PROFILES:")
print(profiles.head())

print("\nFIRST 5 PROFILES:")
print(profiles.head())

print("\nTOP 50 JOB TITLES:")
print(profiles["title"].value_counts().head(50))

print("\nMISSING VALUES:")
print(profiles.isnull().sum())

# Remove repeated items from pipe-separated text
def clean_text(value):
    if pd.isna(value):
        return ""

    items = str(value).split("|")

    cleaned = []
    seen = set()

    for item in items:
        item = item.strip()

        if item and item.lower() not in seen:
            cleaned.append(item)
            seen.add(item.lower())

    return " | ".join(cleaned)


# Clean profile information
text_columns = ["program", "title", "skill", "ability"]

for column in text_columns:
    profiles[column] = profiles[column].apply(clean_text)


# Create one combined resume text
profiles["resume_text"] = (
    profiles["program"] + " | " +
    profiles["title"] + " | " +
    profiles["skill"] + " | " +
    profiles["ability"]
)

# Remove extra separator…

# Clean repeated text caused by merged data
def clean_text(text):
    if pd.isna(text):
        return ""

    parts = [part.strip() for part in str(text).split("|")]
    cleaned = list(dict.fromkeys(parts))

    return " | ".join(cleaned)


# Clean the text columns
text_columns = ["program", "title", "skill", "ability"]

for column in text_columns:
    profiles[column] = profiles[column].apply(clean_text)

    # Create the target label
# 1 = Database Administrator
# 0 = Other roles
profiles["target"] = profiles["title"].str.lower().str.contains(
    "database administrator"
).astype(int)


# Create the text the machine learning model will learn from
profiles["resume_text"] = (
    profiles["program"].fillna("") + " " +
    profiles["title"].fillna("") + " " +
    profiles["skill"].fillna("") + " " +
    profiles["ability"].fillna("")
)


# Save the cleaned dataset
profiles.to_csv("data/cleaned_profiles.csv", index=False)

print("\nCleaned profiles saved successfully!")
print("New shape:", profiles.shape)
print("\nSample resume text:")
print(profiles["resume_text"].head())

print("\nTOP SKILLS:")

print(
    profiles["skill"]
    .value_counts()
    .head(30)
)


print("\nTARGET DISTRIBUTION:")
print(profiles["target"].value_counts())

# Create text for machine learning
profiles["ml_text"] = (
    profiles["program"].fillna("") + " " +
    profiles["skill"].fillna("") + " " +
    profiles["ability"].fillna("")
)

print("\nSAMPLE ML TEXT:")
print(profiles["ml_text"].head())

# Save dataset for machine learning
profiles[["ml_text", "target"]].to_csv(
    "data/model_data.csv",
    index=False
)

print("\nModel data saved successfully!")
