import sys
import requests

URL = sys.argv[1] if len(sys.argv) > 1 else "https://fast-api-practice-65370.containers.snapdeploy.app/predict"

payload = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}

response = requests.post(URL, json=payload, timeout=30)
print("URL:", URL)
print("Status Code:", response.status_code)
print("Prediction:", response.json())
