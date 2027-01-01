import asyncio
import json
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import uuid
from io import BytesIO

import imageio_ffmpeg
import requests
from flask import Flask, jsonify, request, send_file, send_from_directory
from PIL import Image, ImageDraw, ImageFont

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = "/tmp/ai_factory_videos"
os.makedirs(JOBS_DIR, exist_ok=True)

W, H = 540, 960
BAD_WORDS = (
    "omni", "tts", "image", "audio", "live",
    "embedding", "robotics", "computer", "veo", "imagen", "nano"
)


# --- WYWOŁANIA AI (GEMINI + GROQ) ---

def call_groq(api_key, system_prompt, user_prompt):
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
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


def call_ai(api_key, system_prompt, user_prompt):
    if api_key.startswith("gsk_"):
        return call_groq(api_key, system_prompt, user_prompt)
    return call_gemini(api_key, system_prompt, user_prompt)


# --- GENERATOR WIDEO (OBRAZY AI + POLSKI LEKTOR + NAPISY + FFMPEG) ---

def cleanup_old_jobs():
    try:
        entries = [
            os.path.join(JOBS_DIR, d)
            for d in os.listdir(JOBS_DIR)
            if os.path.isdir(os.path.join(JOBS_DIR, d))
        ]
        entries.sort(key=os.path.getmtime)
        while len(entries) > 5:
            shutil.rmtree(entries.pop(0), ignore_errors=True)
    except Exception:
        pass


def get_font(size):
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/tmp/DejaVuSans-Bold.ttf"
    ]
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    try:
        r = requests.get(
            "https://github.com/dejavu-fonts/dejavu-fonts/raw/master/ttf/DejaVuSans-Bold.ttf",
            timeout=6
        )
        if r.status_code == 200 and len(r.content) > 50000:
            with open("/tmp/DejaVuSans-Bold.ttf", "wb") as f:
                f.write(r.content)
            return ImageFont.truetype("/tmp/DejaVuSans-Bold.ttf", size)
    except Exception:
        pass
    return ImageFont.load_default()


def generate_tts(text, out_mp3):
    clean = re.sub(r"[\*#_`\[\]]+", "", text).strip() or "Scena filmu."
    # 1. Próba: naturalny polski lektor (Microsoft Edge Neural)
    try:
        import edge_tts

        async def _run():
            comm = edge_tts.Communicate(clean, "pl-PL-MarekNeural", rate="+6%")
            await comm.save(out_mp3)

        asyncio.run(_run())
        if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 800:
            return True
    except Exception:
        pass

    # 2. Fallback: niezawodny Google TTS po polsku
    from gtts import gTTS
    gTTS(text=clean, lang="pl").save(out_mp3)
    return True


def make_fallback_bg(idx):
    palettes = [
        ((14, 24, 48), (56, 189, 248)),
        ((38, 12, 46), (236, 72, 153)),
        ((12, 38, 34), (16, 185, 129)),
        ((46, 20, 12), (249, 115, 22)),
        ((24, 20, 52), (139, 92, 246)),
    ]
    c1, c2 = palettes[idx % len(palettes)]
    img = Image.new("RGB", (W, H))
    draw = ImageDraw.Draw(img)
    for y in range(H):
        t = y / H
        r = int(c1[0] * (1 - t) + c2[0] * t * 0.45)
        g = int(c1[1] * (1 - t) + c2[1] * t * 0.45)
        b = int(c1[2] * (1 - t) + c2[2] * t * 0.45)
        draw.line([(0, y), (W, y)], fill=(r, g, b))
    return img


def fetch_scene_image(prompt, idx):
    encoded = urllib.parse.quote(f"{prompt}, vertical 9:16, cinematic lighting, realistic photo, high detail")
    seed = int(time.time() * 100) % 100000 + idx * 77
    url = f"https://image.pollinations.ai/prompt/{encoded}?width={W}&height={H}&nologo=true&seed={seed}"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
            im = Image.open(BytesIO(r.content)).convert("RGB")
            ratio = max(W / im.width, H / im.height)
            nw, nh = int(im.width * ratio), int(im.height * ratio)
            resample = getattr(Image, "Resampling", Image).LANCZOS
            im = im.resize((nw, nh), resample)
            left = (nw - W) // 2
            top = (nh - H) // 2
            return im.crop((left, top, left + W, top + H))
    except Exception:
        pass
    return make_fallback_bg(idx)


def wrap_text(draw, text, font, max_w):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        test = (cur + " " + w).strip()
        box = draw.textbbox((0, 0), test, font=font)
        if box[2] - box[0] <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines[:5]


def render_scene_frame(bg_img, caption, idx, total, out_jpg):
    img = bg_img.convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Ciemny gradient na dole pod napisy
    for y in range(int(H * 0.45), H):
        alpha = int(215 * ((y - H * 0.45) / (H * 0.55)))
        od.line([(0, y), (W, y)], fill=(0, 0, 0, alpha))

    # Pasek postępu u góry
    od.rectangle([(24, 28), (W - 24, 36)], fill=(255, 255, 255, 65))
    prog_w = int((W - 48) * ((idx + 1) / max(1, total)))
    od.rectangle([(24, 28), (24 + prog_w, 36)], fill=(56, 189, 248, 255))

    img = Image.alpha_composite(img, overlay)
    draw = ImageDraw.Draw(img)

    # Napisy TikTok
    font = get_font(34)
    lines = wrap_text(draw, caption.upper(), font, W - 64)
    line_h = 44
    total_h = len(lines) * line_h
    y = H - total_h - 110

    for line in lines:
        box = draw.textbbox((0, 0), line, font=font)
        tw = box[2] - box[0]
        x = (W - tw) // 2
        draw.text(
            (x, y), line, font=font,
            fill=(255, 232, 70, 255),
            stroke_width=4, stroke_fill=(0, 0, 0, 255)
        )
        y += line_h

    img.convert("RGB").save(out_jpg, "JPEG", quality=88)


def parse_scenes(raw_text, topic):
    try:
        m = re.search(r"\[.*\]", raw_text, re.S)
        if m:
            arr = json.loads(m.group(0))
            clean = []
            for s in arr[:5]:
                narr = str(s.get("narration") or s.get("text") or "").strip()
                cap = str(s.get("caption") or narr).strip()
                vis = str(s.get("visual_prompt") or s.get("prompt") or topic).strip()
                if narr:
                    clean.append({"narration": narr, "caption": cap[:95], "visual_prompt": vis})
            if clean:
                return clean
    except Exception:
        pass

    # Awaryjny podział, jeśli AI nie zwróci idealnego JSON-a
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", raw_text) if len(p.strip()) > 12]
    if not parts:
        parts = [f"Zobacz historię: {topic}."]
    return [
        {"narration": p[:180], "caption": p[:80], "visual_prompt": f"{topic}, cinematic shot {i+1}"}
        for i, p in enumerate(parts[:4])
    ]


# --- ENDPOINTY FLASK ---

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

    ok, result = call_ai(api_key, system_prompt, user_prompt)
    if not ok:
        return jsonify({"ok": False, "error": result}), 500
    return jsonify({"ok": True, "output": result})


@app.route("/api/video/plan", methods=["POST"])
def video_plan():
    data = request.get_json(force=True)
    api_key = (data.get("api_key") or os.environ.get("GEMINI_API_KEY") or "").strip()
    topic = data.get("topic", "").strip()
    script = data.get("script", "").strip()

    if not api_key:
        return jsonify({"ok": False, "error": "Brak klucza API."}), 400

    sys_p = (
        "Jesteś reżyserem krótkich filmów TikTok/Shorts. "
        "Zwracasz WYŁĄCZNIE poprawną tablicę JSON z dokładnie 5 scenami (bez żadnego tekstu przed ani po JSON)."
    )
    usr_p = (
        f"Temat: {topic}\nScenariusz:\n{script}\n\n"
        "Zamień to na 5 krótkich, dynamicznych scen w JSON. Każda scena musi mieć 3 pola:\n"
        '- "narration": krótkie, naturalne zdanie po polsku dla lektora (max 15 słów)\n'
        '- "caption": krótki napis na ekran po polsku (max 8 słów)\n'
        '- "visual_prompt": szczegółowy opis zdjęcia tej sceny po ANGIELSKU (bez tekstu na obrazku)\n'
        "Zwróć wyłącznie JSON: [{\"narration\":\"...\",\"caption\":\"...\",\"visual_prompt\":\"...\"}]"
    )

    ok, raw = call_ai(api_key, sys_p, usr_p)
    if not ok:
        return jsonify({"ok": False, "error": raw}), 500

    cleanup_old_jobs()
    job_id = uuid.uuid4().hex[:12]
    os.makedirs(os.path.join(JOBS_DIR, job_id), exist_ok=True)
    scenes = parse_scenes(raw, topic)
    return jsonify({"ok": True, "job_id": job_id, "scenes": scenes})


@app.route("/api/video/scene", methods=["POST"])
def video_scene():
    data = request.get_json(force=True)
    job_id = data.get("job_id", "")
    if not re.match(r"^[a-f0-9]{12}$", job_id):
        return jsonify({"ok": False, "error": "Nieprawidłowe ID zadania."}), 400

    idx = int(data.get("index", 0))
    total = int(data.get("total", 5))
    narration = data.get("narration", "")
    caption = data.get("caption", narration)
    visual_prompt = data.get("visual_prompt", "cinematic scene")

    job_dir = os.path.join(JOBS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    audio_path = os.path.join(job_dir, f"audio_{idx}.mp3")
    img_path = os.path.join(job_dir, f"frame_{idx}.jpg")
    clip_path = os.path.join(job_dir, f"scene_{idx}.mp4")

    try:
        generate_tts(narration, audio_path)
        bg = fetch_scene_image(visual_prompt, idx)
        render_scene_frame(bg, caption, idx, total, img_path)

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y",
            "-loop", "1", "-framerate", "24", "-i", img_path,
            "-i", audio_path,
            "-c:v", "libx264", "-tune", "stillimage", "-preset", "ultrafast",
            "-crf", "28", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1",
            "-shortest", "-t", "18",
            "-movflags", "+faststart",
            clip_path
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
        if res.returncode != 0:
            return jsonify({"ok": False, "error": "FFmpeg: " + res.stderr[-250:]}), 500
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/video/merge", methods=["POST"])
def video_merge():
    data = request.get_json(force=True)
    job_id = data.get("job_id", "")
    count = int(data.get("count", 0))
    if not re.match(r"^[a-f0-9]{12}$", job_id) or count < 1:
        return jsonify({"ok": False, "error": "Brak scen do połączenia."}), 400

    job_dir = os.path.join(JOBS_DIR, job_id)
    list_path = os.path.join(job_dir, "list.txt")
    final_path = os.path.join(job_dir, "final.mp4")

    with open(list_path, "w") as f:
        for i in range(count):
            clip = os.path.join(job_dir, f"scene_{i}.mp4")
            if os.path.exists(clip):
                f.write(f"file '{clip}'\n")

    try:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y",
            "-f", "concat", "-safe", "0", "-i", list_path,
            "-c", "copy", "-movflags", "+faststart",
            final_path
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if res.returncode != 0:
            return jsonify({"ok": False, "error": "Merge FFmpeg: " + res.stderr[-250:]}), 500
        return jsonify({"ok": True, "video_url": f"/api/video/file/{job_id}.mp4"})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/video/file/<job_id>.mp4")
def serve_video(job_id):
    if not re.match(r"^[a-f0-9]{12}$", job_id):
        return "Not found", 404
    final_path = os.path.join(JOBS_DIR, job_id, "final.mp4")
    if not os.path.exists(final_path):
        return "Not found", 404
    return send_file(final_path, mimetype="video/mp4")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
