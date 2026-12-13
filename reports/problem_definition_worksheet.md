# AI Problem Definition Worksheet

**Problem Name:** Educational Placement-Outcome Classification

1. **Objective:** Explore whether selected academic and preparation features classify a recorded placement outcome.
2. **Input data:** A local CSV with 100,000 rows and 26 columns. Its original source, identity, and licence are unverified; do not describe it as a GitHub or Kaggle dataset without evidence.
3. **Expected output:** A Placed / Not Placed estimate for exploration only, not a student's eligibility or hiring decision.
4. **Problem type:** Supervised - Classification
5. **Evaluation:** Stratified 80:20 holdout and five-fold training cross-validation; compare with the majority-class baseline. Latest recorded holdout accuracy is 0.5669 versus 0.5446 baseline, with ROC-AUC 0.5819.
6. **Risks:**
   - Weak predictive signal and unverified dataset provenance.
   - `salary_package_lpa` leaks the outcome and is excluded.
   - Excluding demographic fields does not establish fairness.
   - Results may not generalize to other institutions or cohorts.
7. **Expertise needed:** Python Developer, Data Analyst, Placement Cell Coordinator
