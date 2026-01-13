import pandas as pd
import joblib
from sklearn.metrics import accuracy_score
import os

THRESHOLD = 0.80


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
METRICS_PATH = os.path.join(REPORTS_DIR, "metrics.txt")

data = pd.read_csv(DATA_PATH)
X = data[["feature1", "feature2"]]
y = data["label"]

model = joblib.load(MODEL_PATH)


predictions = model.predict(X)
accuracy = accuracy_score(y, predictions)


os.makedirs(REPORTS_DIR, exist_ok=True)
with open(METRICS_PATH, "w") as f:
    f.write(f"Accuracy: {accuracy}")

print(f"Accuracy: {accuracy}")

if accuracy < THRESHOLD:
    raise Exception("Model accuracy below threshold")
else:
    print("Model meets performance threshold")
