import requests
import sys

BASE_URL = "http://localhost:8000"

def check_api():
    print(f"Checking API at {BASE_URL}...")
    try:
        # Check Health
        resp = requests.get(f"{BASE_URL}/health")
        if resp.status_code == 200:
            print("✅ API is ONLINE")
            print("   Response:", resp.json())
        else:
            print(f"❌ API returned status {resp.status_code}")
            return False

        # Check Model Info
        models = ["diabetes", "cardiovascular", "stroke"]
        print("\nChecking Models:")
        for model in models:
            resp = requests.get(f"{BASE_URL}/models/{model}/info")
            if resp.status_code == 200:
                print(f"   ✅ Model '{model}' loaded")
            else:
                print(f"   ⚠️ Model '{model}' NOT loaded status {resp.status_code}")

        return True
    
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to API. Is Docker running?")
        print("   Try: docker-compose up --build -d")
        return False

if __name__ == "__main__":
    success = check_api()
    if not success:
        sys.exit(1)
    print("\n---------------------------------------------------")
    print("API is ready to accept requests.")
    print("Documentation available at: http://localhost:8000/docs")
    print("Dashboard available at: http://localhost:8501")
    print("---------------------------------------------------")
