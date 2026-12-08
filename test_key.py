"""Checks which Gemini models your API key can use. Never prints the key."""
import os
from getpass import getpass
from google import genai

key = (os.environ.get("GEMINI_API_KEY") or getpass("Paste your Gemini API key (hidden): ")).strip()
print("Key length:", len(key), "| starts with:", key[:3])
client = genai.Client(api_key=key)

def check(label, fn):
    try:
        fn()
        print(f"OK    {label}")
    except Exception as e:
        print(f"FAIL  {label}  ->  {str(e)[:120].replace(chr(10), ' ')}")

check("list models", lambda: list(client.models.list()))
for m in ["gemini-embedding-001", "gemini-embedding-2"]:
    check(f"embed    {m}", lambda m=m: client.models.embed_content(model=m, contents="hello"))
for m in ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.5-flash"]:
    check(f"generate {m}", lambda m=m: client.models.generate_content(model=m, contents="Say hi"))
