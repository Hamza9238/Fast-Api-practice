import os
import sys
import time
import requests
from huggingface_hub import HfApi, get_token

SPACE_NAME = os.environ.get("HF_SPACE_NAME", "mlops-fastapi-lab")
FILES_TO_UPLOAD = [
    "Dockerfile",
    "main.py",
    "requirements.txt",
    "model.joblib",
    "train.py",
]


def main():
    token = os.environ.get("HF_TOKEN") or (sys.argv[1] if len(sys.argv) > 1 else None) or get_token()
    if not token:
        print("Error: No Hugging Face token provided. Set HF_TOKEN or pass it as an argument.")
        sys.exit(1)

    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{SPACE_NAME}"
    print(f"Authenticated as: {user}")
    print(f"Creating/ensuring public Docker Space: {repo_id}")

    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=False,
        exist_ok=True,
    )

    for filename in FILES_TO_UPLOAD:
        print(f"Uploading {filename}...")
        api.upload_file(
            path_or_fileobj=filename,
            path_in_repo=filename,
            repo_id=repo_id,
            repo_type="space",
            commit_message=f"Upload {filename}",
        )

    space_url = f"https://huggingface.co/spaces/{repo_id}"
    subdomain = f"{user}-{SPACE_NAME}".lower().replace("_", "-").replace(".", "-")
    base_url = f"https://{subdomain}.hf.space"
    docs_url = f"{base_url}/docs"
    predict_url = f"{base_url}/predict"

    print(f"\nSpace URL: {space_url}")
    print(f"Waiting for Space to finish building and start running...")

    for attempt in range(60):
        runtime = api.get_space_runtime(repo_id=repo_id)
        stage = runtime.stage
        print(f"[{attempt + 1}/60] Space stage: {stage}")
        if stage == "RUNNING":
            break
        if stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
            print(f"Deployment failed with stage: {stage}")
            sys.exit(1)
        time.sleep(10)
    else:
        print("Timed out waiting for Space to reach RUNNING state.")
        sys.exit(1)

    print(f"\nTesting live endpoint: {predict_url}")
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    for _ in range(6):
        try:
            resp = requests.post(predict_url, json=payload, timeout=30)
            if resp.status_code == 200:
                print("Status Code:", resp.status_code)
                print("Prediction:", resp.json())
                break
            print("Received status:", resp.status_code, resp.text[:200])
        except Exception as exc:
            print("Waiting for endpoint to be reachable:", exc)
        time.sleep(5)

    print("\n=== Deliverables ===")
    print("1. Public Space URL:", space_url)
    print("2. Direct Swagger Docs URL:", docs_url)
    print("3. Direct Predict URL:", predict_url)


if __name__ == "__main__":
    main()
