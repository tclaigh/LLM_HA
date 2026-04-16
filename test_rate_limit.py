import os
import time
import logging
from google import genai
from dotenv import load_dotenv

# Configure minimal logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - Request %(message)s")
logger = logging.getLogger("RateLimitTest")

# Load environment variables
load_dotenv("voice_to_json_app/.env")
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    print("Error: GEMINI_API_KEY not found.")
    exit(1)

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3-flash-preview"

def test_rate_limit():
    print(f"Starting Rate Limit Test for {MODEL_NAME}...")
    print("Strategy: Send 1 request every 2 seconds until failure or 30 requests.")
    
    success_count = 0
    start_time = time.time()
    
    max_requests = 30
    delay_seconds = 2.0 # Conservative start

    timestamps = []

    for i in range(max_requests):
        try:
            req_start = time.time()
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents="Hello, just testing rate limits."
            )
            req_end = time.time()
            
            timestamps.append(req_end)
            
            # Simple rolling calculation of RPM based on last 60s (if we had enough data)
            # But here we just count how many we did in the elapsed time.
            elapsed = req_end - start_time
            current_rpm = (i + 1) / (elapsed / 60) if elapsed > 0 else 0
            
            logger.info(f"#{i+1} Success. (Latency: {req_end-req_start:.2f}s) - Approx RPM pace: {current_rpm:.1f}")
            
            success_count += 1
            time.sleep(delay_seconds) 

        except Exception as e:
            elapsed = time.time() - start_time
            print(f"\n[!] Hit Limit or Error at Request #{i+1}")
            print(f"Error details: {e}")
            print(f"-"*30)
            print(f"Summary:")
            print(f"Successful Requests: {success_count}")
            print(f"Time Elapsed: {elapsed:.2f} seconds")
            if elapsed > 0:
                print(f"Effective Rate: {success_count / (elapsed/60):.2f} RPM")
            return

    print(f"\n[=] Completed {max_requests} requests without hitting limit.")
    elapsed = time.time() - start_time
    print(f"Time Elapsed: {elapsed:.2f} seconds")
    print(f"Pace maintained: {success_count / (elapsed/60):.2f} RPM")

if __name__ == "__main__":
    test_rate_limit()
