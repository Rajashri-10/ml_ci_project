import os
import joblib
import subprocess

def setup_module(module):
    """
    This runs ONCE before all tests.
    It ensures the model is trained before testing.
    """
    subprocess.run(["python", "src/train.py"], check=True)

def test_model_file_exists():
    assert os.path.exists("models/model.pkl")

def test_model_can_predict():
    model = joblib.load("models/model.pkl")
    prediction = model.predict([[5, 6]])
    assert prediction is not None
