# AI Problem Definition Worksheet

**Problem Name:** Placement Eligibility Prediction

1. **Need:** Find students not placement ready, early
2. **Input data:** GitHub CSV file, 100,000 students, 26 columns (CGPA, projects, skills etc.)
3. **Expected output:** Placed / Not Placed for a new student
4. **Problem type:** Supervised - Classification
5. **Success metric:** Accuracy better than 54% baseline (we got about 57%)
6. **Risks:**
   - Weak data -> low accuracy
   - Salary column -> data leakage (removed)
   - Gender, branch -> unfair prediction
7. **Expertise needed:** Python Developer, Data Analyst, Placement Cell Coordinator
