# 3MTT Resume Classifier

## Project Overview

The 3MTT Resume Classifier is a machine learning project that automatically screens resumes and predicts whether a candidate's resume belongs to the FIT or NOT FIT category for the target role represented in the training dataset.

The system accepts a resume as text and provides:

- FIT or NOT FIT prediction
- ML Fit Probability
- Matched skills
- Missing skills
- Skill Match Score
- Recommendations for improving the resume

The project was developed as part of the 3MTT NextGen Cohort Capstone Project.

---

## Problem Statement

Recruiters may receive a large number of resumes for a single job opening. Manually reviewing every resume can be time-consuming and may make the initial screening process inefficient.

This project explores how machine learning and natural language processing can be used to automate the first stage of resume screening.

The system analyses resume text and uses patterns learned from the training data to classify a resume.

---

## Project Objective

The main objective is to develop a machine learning system that can:

1. Accept resume text as input.
2. Classify the resume as FIT or NOT FIT.
3. Provide an ML Fit Probability.
4. Identify relevant skills present in the resume.
5. Identify skills that are missing from the predefined skill list.
6. Provide recommendations that may help improve the resume.

---

## Dataset

The project uses a resume-related dataset containing information about people, education, experience, skills and abilities.

The original data was provided in multiple CSV files and was combined and processed before being used for machine learning.

The main data sources include:

- People
- Abilities
- Education
- Experience
- Person Skills
- Skills

The processed dataset contains thousands of resume profiles.

---

## Data Preparation

The raw datasets were loaded and combined to create candidate profiles.

The data preparation process included:

1. Loading the CSV files.
2. Exploring the structure of the datasets.
3. Combining related information using candidate identifiers.
4. Cleaning text fields.
5. Handling missing values.
6. Removing duplicate information.
7. Creating a combined text representation of candidate profiles.
8. Creating the target variable.
9. Preparing the final machine learning dataset.

The processed data was saved for use during model training.

---

## Machine Learning Approach

The project uses Natural Language Processing and supervised machine learning.

### TF-IDF

Term Frequency-Inverse Document Frequency (TF-IDF) was used to convert resume text into numerical features that the machine learning model can understand.

TF-IDF gives greater importance to words that are useful for distinguishing documents while reducing the importance of very common words.

### Logistic Regression

Logistic Regression was used as the classification algorithm.

The model learns patterns in the TF-IDF representation of the training resumes and uses those patterns to predict whether a new resume belongs to the FIT or NOT FIT class.

The trained model was saved using Joblib.

---

## Model Evaluation

The dataset was divided into training and testing sets.

Approximately:

- Training samples: 43,946
- Testing samples: 10,987

The trained model achieved approximately:

*97.01% test accuracy*

Additional evaluation included:

- Precision
- Recall
- F1-score
- Confusion matrix

The evaluation results were used to assess how well the model classified previously unseen test data.

### Important Interpretation

The reported accuracy represents performance on the available test dataset.

It does not mean that the model will achieve the same performance on every real-world resume or across every profession.

The model's ML Fit Probability represents how strongly the trained model associates a submitted resume with the FIT class. It should not be interpreted as a guaranteed measure of a candidate's professional qualification.

---

## Resume Screening Features

### 1. FIT / NOT FIT Prediction

The trained machine learning model predicts whether the submitted resume belongs to the FIT or NOT FIT class.

### 2. ML Fit Probability

The system displays the model's estimated probability for the FIT class.

### 3. Skill Analysis

A predefined set of skills relevant to the target role is used to analyse the submitted resume.

The system identifies:

- Matched skills
- Missing skills
- Skill Match Score

### 4. Recommendations

The system provides general recommendations based on the detected skill gaps and resume content.

The recommendations are intended to support resume improvement and should not encourage candidates to claim skills they do not actually possess.

---

## Project Structure

```text
3MTT Resume Classifier/
│
├── data/
│   ├── 01_people.csv
│   ├── 02_abilities.csv
│   ├── 03_education.csv
│   ├── 04_experience.csv
│   ├── 05_person_skills.csv
│   ├── 06_skills.csv
│   ├── combined_profiles.csv
│   ├── cleaned_profiles.csv
│   └── model_data.csv
│
├── models/
│   └── resume_classifier.joblib
│
├── 01_explore_data.py
├── 02_build_profiles.py
├── 03_prepare_data.py
├── 04_train_model.py
├── 05_predict_resume.py
├── README.md
└── requirements.txt