import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_query():
    print("Testing /query (SSE)...")
    payload = {"query": "What is the impact of AI on software engineering?"}
    response = requests.post(f"{BASE_URL}/query", json=payload, stream=True)
    for line in response.iter_lines():
        if line:
            print(line.decode('utf-8'))
    print("Done.\n")

def test_trace(job_id):
    print(f"Testing /trace/{job_id}...")
    response = requests.get(f"{BASE_URL}/trace/{job_id}")
    print(json.dumps(response.json(), indent=2))
    print("Done.\n")

def test_eval_latest():
    print("Testing /eval/latest...")
    response = requests.get(f"{BASE_URL}/eval/latest")
    print(json.dumps(response.json(), indent=2))
    print("Done.\n")

def test_eval_rerun():
    print("Testing /eval/rerun...")
    response = requests.post(f"{BASE_URL}/eval/rerun")
    print(json.dumps(response.json(), indent=2))
    print("Done.\n")

def test_prompt_review(prompt_id):
    print(f"Testing /prompt/review for prompt {prompt_id}...")
    payload = {"prompt_id": str(prompt_id), "approved": True}
    response = requests.post(f"{BASE_URL}/prompt/review", json=payload)
    print(json.dumps(response.json(), indent=2))
    print("Done.\n")

if __name__ == "__main__":
    # Note: These tests assume the server is running (e.g., via docker-compose)
    print("Starting Smoke Tests...\n")
    try:
        # 1. Test Query
        test_query()
        
        # 2. Test Eval Latest
        test_eval_latest()
        
        # 3. Test Eval Rerun
        test_eval_rerun()
        
        # 4. Test Prompt Review (assuming some prompt was proposed)
        # test_prompt_review(1)
        
    except Exception as e:
        print(f"Tests failed: {e}")
