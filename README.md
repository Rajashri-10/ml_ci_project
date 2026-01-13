# Continuous Integration for Model Training

## Project Description
This project demonstrates a CI pipeline for a Machine Learning application where:
- Model training runs on every code change
- Unit tests are executed automatically
- Model performance is evaluated
- Pipeline fails if performance is below a threshold

## Tools Used
- Python
- Scikit-learn
- PyTest
- GitHub Actions

## CI Workflow
1. Install dependencies
2. Run unit tests
3. Train model
4. Evaluate model performance
5. Fail pipeline if accuracy < 0.80
