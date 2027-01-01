import os
import requests
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS = ["gemini-3.8-flash", "gemini-3.0-flash", "gemini-2.5-flash"]


def find_working_models(api_key):
    try:
        r = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
            timeout=15
        )
        if r.status_code != 200:
            return []
        found = []
        for m in r.json().get("models", []):
            name = m.get("name", "").replace("models/", "")
            methods = m.get("supportedGenerationMethods", [])
            if (
                "generateContent" in methods
                and "gemini" in name
                and "flash" in name
                and not any(x in name for x in ("tts", "image", "audio", "live", "embedding"))
            ):
                found.append(name)
        found.sort(reverse=True)
        return found
    except Exception:
        return []


def call_gemini(api_key, system_prompt, user_prompt):
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.8}
    }

    candidates = list(MODELS)
    tried = set()
    last_error = "Nieznany błąd API"

    for pass_num in range(2):
        for model in candidates:
            if model in tried:
                continue
            tried.add(model)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            try:
                res = requests.post(url, json=payload, timeout=28)
                data = res.json()
                if res.status_code == 200:
                    parts = data["candidates"][0]["content"]["parts"]
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    return True, text.strip()
                msg = data.get("error", {}).get("message", f"HTTP {res.status_code}")
                last_error = msg
                if res.status_code in (400, 404) and (
                    "no longer available" in msg.lower() or "not found" in msg.lower()
                ):
                    continue
                return False, msg
            except Exception as e:
                last_error = str(e)

        if pass_num == 0:
            candidates = find_working_models(api_key)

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
        return jsonify({"ok": False, "error": "Brak klucza API! Wklej darmowy klucz z Google AI Studio."}), 400
    if not user_prompt:
        return jsonify({"ok": False, "error": "Wpisz najpierw temat zadania."}), 400

    ok, result = call_gemini(api_key, system_prompt, user_prompt)
    if not ok:
        return jsonify({"ok": False, "error": result}), 500
    return jsonify({"ok": True, "output": result})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
