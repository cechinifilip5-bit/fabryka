import os
import time
import requests
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BAD_WORDS = (
    "omni", "tts", "image", "audio", "live",
    "embedding", "robotics", "computer", "veo", "imagen", "nano"
)


def call_groq(api_key, system_prompt, user_prompt):
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    last_error = "Błąd Groq API"
    for model in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.8
        }
        try:
            res = requests.post(url, headers=headers, json=payload, timeout=22)
            data = res.json()
            if res.status_code == 200:
                return True, data["choices"][0]["message"]["content"].strip()
            last_error = data.get("error", {}).get("message", f"HTTP {res.status_code}")
        except Exception as e:
            last_error = str(e)
    return False, last_error


def find_working_models(api_key):
    try:
        r = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
            timeout=10
        )
        if r.status_code != 200:
            return []
        t1, t2, t3, t4 = [], [], [], []
        for m in r.json().get("models", []):
            name = m.get("name", "").replace("models/", "")
            methods = m.get("supportedGenerationMethods", [])
            if "generateContent" not in methods:
                continue
            if any(b in name.lower() for b in BAD_WORDS):
                continue
            if "gemini" in name and "flash-lite" in name:
                t1.append(name)
            elif "gemini" in name and "flash" in name:
                t2.append(name)
            elif "gemini" in name:
                t3.append(name)
            elif "gemma" in name:
                t4.append(name)
        for t in (t1, t2, t3, t4):
            t.sort(reverse=True)
        return (t1 + t2 + t3 + t4)[:10]
    except Exception:
        return []


def call_gemini(api_key, system_prompt, user_prompt):
    candidates = find_working_models(api_key)
    if not candidates:
        candidates = ["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemma-3-27b-it"]

    start = time.time()
    last_error = "Brak dostępnego darmowego modelu na tym kluczu."

    for model in candidates:
        if time.time() - start > 23:
            break

        if "gemma" in model.lower():
            combined = f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt
            payload = {
                "contents": [{"role": "user", "parts": [{"text": combined}]}],
                "generationConfig": {"temperature": 0.8}
            }
        else:
            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.8}
            }

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        try:
            res = requests.post(url, json=payload, timeout=20)
            data = res.json()
            if res.status_code == 200:
                parts = data["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                return True, text.strip()

            msg = data.get("error", {}).get("message", f"HTTP {res.status_code}")
            last_error = f"({model}) {msg}"
            if "api key not valid" in msg.lower():
                return False, "Nieprawidłowy klucz API."
            if res.status_code in (400, 403, 404, 429):
                continue
            return False, last_error
        except Exception as e:
            last_error = f"({model}) {e}"

    return False, last_error


@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/api/status")
def status():
    return jsonify({"has_server_key": bool(os.environ.get("GEMINI_API_KEY"))})


@app.route("/api/agent", methods=["POST"])
def run_agent():
    data = request.get_json(force=True)
    api_key = (data.get("api_key") or os.environ.get("GEMINI_API_KEY") or "").strip()
    system_prompt = data.get("system_prompt", "").strip()
    user_prompt = data.get("user_prompt", "").strip()

    if not api_key:
        return jsonify({"ok": False, "error": "Brak klucza API! Wklej klucz Google AI Studio albo Groq."}), 400
    if not user_prompt:
        return jsonify({"ok": False, "error": "Wpisz najpierw temat zadania."}), 400

    if api_key.startswith("gsk_"):
        ok, result = call_groq(api_key, system_prompt, user_prompt)
    else:
        ok, result = call_gemini(api_key, system_prompt, user_prompt)

    if not ok:
        return jsonify({"ok": False, "error": result}), 500
    return jsonify({"ok": True, "output": result})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
