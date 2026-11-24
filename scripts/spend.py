"""Current spend: OpenRouter key usage and credits, Modal's bill this month, and running Modal containers.

    uv run python scripts/spend.py"""

import json
import os
import subprocess
import urllib.request

from dotenv import load_dotenv

load_dotenv()


def openrouter(path: str) -> dict:
    req = urllib.request.Request(f"https://openrouter.ai/api/v1/{path}",
                                 headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["data"]


def modal(*args: str) -> str:
    return subprocess.run(["modal", *args], capture_output=True, text=True, check=False).stdout.strip()


key = openrouter("key")
print(f"OpenRouter key: usage ${key.get('usage', 0):.2f} (today ${key.get('usage_daily', 0):.2f}), "
      f"limit {key.get('limit')}, remaining {key.get('limit_remaining')}")
try:
    credits = openrouter("credits")
    print(f"OpenRouter account: credits ${credits['total_credits']:.2f}, used ${credits['total_usage']:.2f}")
except Exception as ex:  # needs a management key on some accounts
    print(f"OpenRouter account credits unavailable: {ex}")
print(f"\nModal this month:\n{modal('billing', 'summary')}")
print(f"\nRunning Modal containers:\n{modal('container', 'list')}")
