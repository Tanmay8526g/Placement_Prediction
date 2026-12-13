"""Command-line entry point for the shared PlaceWise prediction function."""

from src.predict import predict_student


if __name__ == "__main__":
    example = {
        "cgpa": 7.5, "internships_count": 2, "projects_count": 3,
        "certifications_count": 2, "coding_skill_score": 75.0,
        "aptitude_score": 65.0, "communication_skill_score": 70.0,
        "mock_interview_score": 68.0, "attendance_percentage": 85.0, "backlogs": 0,
    }
    label, probability = predict_student(example)
    if probability is None:
        print(f"{label} (probability not displayed: independent calibration is unavailable)")
    else:
        print(f"{label} (calibrated probability of placed: {probability:.1%})")
