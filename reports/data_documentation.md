# Data Documentation

**Project:** Placement Eligibility Predictor

---

**What is Data Documentation?** While building an AI model we take many decisions. We must write these decisions down so that other people can understand our work. For this project, the answers are given below.

### Q1. Where did the data come from?

**Ans:** We downloaded a ready-made dataset from GitHub. The file is `student_placement_prediction_dataset_2026.csv` (about 20.5 MB). It has records of 100,000 students and 26 columns, such as CGPA, projects, internships, skill scores, attendance and placement status. We loaded it in Python with `pd.read_csv()`, and it can also be opened in Excel.

### Q2. Why did we select these features?

**Ans:** We selected CGPA, internships, projects, certifications, coding skill, aptitude, communication skill, mock interview score, attendance and backlogs. These are the things companies usually check while selecting students. The target column is `placement_status` (Placed / Not Placed).

### Q3. Why did we remove certain data?

**Ans:** We removed `student_id` because it is only a number and does not help in prediction. We also removed `salary_package_lpa`, because it is 0 for every Not Placed student, so it gives away the answer (data leakage). We did not use gender, branch and college tier, to avoid an unfair prediction. We checked for duplicate rows and found none.

### Q4. How did we handle missing values?

**Ans:** We checked with `isnull().sum()` and found 0 missing values in all 26 columns, so nothing had to be filled. If any value was missing, we would have used `fillna()` with the column mean, as we practised in class.

### Q5. Why did we select an 80:20 split?

**Ans:** We used 80% of the data (80,000 students) to train the model and kept 20% (20,000 students) to test it. Training needs more data, but some data must stay unseen to check the model honestly. We used `random_state=42`, so the split stays the same every time we run the code, and `stratify`, so that Placed and Not Placed students (about 54:46) are in the same proportion in both sets.

### Q6. What are the limitations of the model?

**Ans:** The accuracy is low, around 57%, which is only a little better than always guessing "Placed" (54%). This means the columns in this dataset are not strongly related to the result. We also do not know exactly how the dataset was collected, so it may not match real college data. The prediction is only a guide, not a final decision.
