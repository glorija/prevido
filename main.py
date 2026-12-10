from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic_settings import BaseSettings
import os
import uuid
import subprocess
import shutil
from pathlib import Path
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from deep_translator import GoogleTranslator
import httpx

load_dotenv()

class Settings(BaseSettings):
    elevenlabs_api_key: str = os.getenv("ELEVENLABS_API_KEY", "")
    deepl_api_key: str = os.getenv("DEEPL_API_KEY", "")
    app_password: str = os.getenv("APP_PASSWORD", "prevido2026")
    max_file_size_mb: int = 200

settings = Settings()

app = FastAPI(title="Prevido")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

LANG_MAP = {
    "hr": "hr",
    "en": "en",
    "de": "de",
    "fr": "fr",
    "es": "es",
    "it": "it",
    "ru": "ru",
    "uk": "uk",
}

# Clear, natural voice that works well multilingually
DEFAULT_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"  # Rachel

def check_auth(request: Request):
    password = request.cookies.get("prevido_auth")
    return password == settings.app_password


def run_ffmpeg(cmd: list):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg greška: {result.stderr[:400]}")
    return result


def extract_audio(video_path: Path, audio_path: Path):
    run_ffmpeg([
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "libmp3lame", "-ar", "44100", "-ac", "1",
        str(audio_path)
    ])


def replace_audio(video_path: Path, new_audio_path: Path, output_path: Path):
    run_ffmpeg([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(new_audio_path),
        "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        str(output_path)
    ])


async def transcribe_audio(audio_path: Path) -> str:
    if not settings.elevenlabs_api_key:
        raise RuntimeError("ELEVENLABS_API_KEY nije postavljen u Railway Variables")

    # Prefer direct HTTP call for reliability
    with open(audio_path, "rb") as f:
        audio_data = f.read()

    async with httpx.AsyncClient(timeout=180) as http:
        resp = await http.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": settings.elevenlabs_api_key},
            files={"file": ("audio.mp3", audio_data, "audio/mpeg")},
            data={
                "model_id": "scribe_v3",
            },
        )

        if resp.status_code != 200:
            # try older model as fallback
            resp2 = await http.post(
                "https://api.elevenlabs.io/v1/speech-to-text",
                headers={"xi-api-key": settings.elevenlabs_api_key},
                files={"file": ("audio.mp3", audio_data, "audio/mpeg")},
                data={"model_id": "scribe_v2"},
            )
            if resp2.status_code != 200:
                raise RuntimeError(f"Speech-to-Text greška: {resp.status_code} - {resp.text[:300]}")
            data = resp2.json()
        else:
            data = resp.json()

    text = data.get("text") or data.get("transcript") or ""
    text = text.strip()
    if not text:
        raise RuntimeError("Nije detektiran govor u videu (prazan transcript)")
    return text




def translate_text(text: str, target_lang: str) -> str:
    """Translate using DeepL (preferred) with fallbacks."""
    if not text.strip():
        return text

    # DeepL language codes (uppercase)
    deepl_lang_map = {
        "hr": "HR",
        "en": "EN",
        "de": "DE",
        "fr": "FR",
        "es": "ES",
        "it": "IT",
        "ru": "RU",
        "uk": "UK",
    }
    target = deepl_lang_map.get(target_lang, target_lang.upper())

    # 1) DeepL Free / Pro
    if settings.deepl_api_key:
        try:
            # Free keys end with :fx → use api-free.deepl.com
            base = "https://api-free.deepl.com" if settings.deepl_api_key.endswith(":fx") else "https://api.deepl.com"
            # Split into chunks (DeepL limit ~50k chars, we stay safe)
            chunks = [text[i:i+4000] for i in range(0, len(text), 4000)]
            translated_parts = []
            for chunk in chunks:
                resp = httpx.post(
                    f"{base}/v2/translate",
                    headers={
                        "Authorization": f"DeepL-Auth-Key {settings.deepl_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "text": [chunk],
                        "target_lang": target,
                        "source_lang": "EN",  # we know STT is usually English for now
                    },
                    timeout=60,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    part = data["translations"][0]["text"]
                    translated_parts.append(part)
                else:
                    raise RuntimeError(f"DeepL {resp.status_code}: {resp.text[:200]}")
            result = "".join(translated_parts).strip()
            if result:
                return result
        except Exception as e:
            # Fall through to other methods
            pass

    # 2) Fallback: unofficial Google
    try:
        chunks = [text[i:i+900] for i in range(0, len(text), 900)]
        translated_chunks = []
        for chunk in chunks:
            resp = httpx.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": "auto", "tl": target_lang, "dt": "t", "q": chunk},
                timeout=30,
            )
            if resp.status_code == 200:
                data = resp.json()
                part = "".join([item[0] for item in data[0] if item and item[0]])
                translated_chunks.append(part)
            else:
                raise RuntimeError(f"status {resp.status_code}")
        result = "".join(translated_chunks).strip()
        if result:
            return result
    except Exception:
        pass

    # 3) Last fallback
    try:
        translated = GoogleTranslator(source="auto", target=target_lang).translate(text[:4000])
        if translated and str(translated).strip():
            return str(translated).strip()
    except Exception:
        pass

    raise RuntimeError("TRANSLATE_FAIL v1.4 – DeepL i fallbackovi nisu uspjeli. Provjeri DEEPL_API_KEY.")


def text_to_speech(text: str, output_audio_path: Path):
    if not settings.elevenlabs_api_key:
        raise RuntimeError("ELEVENLABS_API_KEY nije postavljen")

    client = ElevenLabs(api_key=settings.elevenlabs_api_key)

    # Try best quality multilingual models in order
    models_to_try = ["eleven_multilingual_v2", "eleven_v3", "eleven_turbo_v2_5"]

    last_error = None
    for model_id in models_to_try:
        try:
            audio = client.text_to_speech.convert(
                text=text,
                voice_id=DEFAULT_VOICE_ID,
                model_id=model_id,
                output_format="mp3_44100_128",
            )
            with open(output_audio_path, "wb") as f:
                for chunk in audio:
                    if chunk:
                        f.write(chunk)
            return  # success
        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(f"Text-to-Speech nije uspio: {last_error}")


async def process_video(input_path: Path, output_path: Path, target_lang: str) -> str:
    """Returns a short success note with detected languages / lengths."""
    job_id = input_path.stem
    temp_audio = UPLOAD_DIR / f"{job_id}_orig.mp3"
    temp_tts = UPLOAD_DIR / f"{job_id}_tts.mp3"

    try:
        extract_audio(input_path, temp_audio)

        original_text = await transcribe_audio(temp_audio)
        translated_text = translate_text(original_text, target_lang)

        text_to_speech(translated_text, temp_tts)
        replace_audio(input_path, temp_tts, output_path)

        preview = translated_text[:120] + ("..." if len(translated_text) > 120 else "")
        return f"Prevedeno na {target_lang}. Pregled: {preview}"

    finally:
        for p in [temp_audio, temp_tts]:
            if p.exists():
                p.unlink(missing_ok=True)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    if not check_auth(request):
        return templates.TemplateResponse("login.html", {"request": request})
    return templates.TemplateResponse("index.html", {
        "request": request,
        "languages": [
            {"code": "hr", "name": "Hrvatski"},
            {"code": "en", "name": "English"},
            {"code": "de", "name": "Deutsch"},
            {"code": "fr", "name": "Français"},
            {"code": "es", "name": "Español"},
            {"code": "it", "name": "Italiano"},
            {"code": "ru", "name": "Русский"},
            {"code": "uk", "name": "Українська"},
        ]
    })


@app.post("/login")
async def login(request: Request, password: str = Form(...)):
    if password == settings.app_password:
        response = RedirectResponse(url="/", status_code=303)
        response.set_cookie(key="prevido_auth", value=password, httponly=True, max_age=60*60*24*7)
        return response
    return templates.TemplateResponse("login.html", {
        "request": request,
        "error": "Pogrešna lozinka"
    })


@app.get("/logout")
async def logout():
    response = RedirectResponse(url="/", status_code=303)
    response.delete_cookie("prevido_auth")
    return response


@app.post("/upload")
async def upload_video(
    request: Request,
    file: UploadFile = File(...),
    target_lang: str = Form(...)
):
    if not check_auth(request):
        raise HTTPException(status_code=401, detail="Unauthorized")

    if not file.content_type or not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Molimo uploadajte video datoteku")

    if target_lang not in LANG_MAP:
        raise HTTPException(status_code=400, detail="Nepodržani jezik")

    job_id = str(uuid.uuid4())
    file_ext = Path(file.filename).suffix or ".mp4"
    input_path = UPLOAD_DIR / f"{job_id}{file_ext}"
    output_path = OUTPUT_DIR / f"{job_id}_translated.mp4"

    content = await file.read()
    if len(content) > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Datoteka je prevelika (max {settings.max_file_size_mb}MB)")

    with open(input_path, "wb") as f:
        f.write(content)

    try:
        note = await process_video(input_path, output_path, target_lang)
        return {
            "job_id": job_id,
            "status": "completed",
            "message": f"Video je uspješno preveden! {note}",
            "download_url": f"/download/{job_id}"
        }
    except Exception as e:
        # Do NOT silently fall back to original – show the real error
        error_msg = str(e)[:300]
        return {
            "job_id": job_id,
            "status": "error",
            "message": f"Obrada nije uspjela: {error_msg}",
            "download_url": None
        }


@app.get("/download/{job_id}")
async def download(job_id: str, request: Request):
    if not check_auth(request):
        raise HTTPException(status_code=401, detail="Unauthorized")

    output_path = OUTPUT_DIR / f"{job_id}_translated.mp4"
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="Video nije pronađen")

    return FileResponse(
        path=output_path,
        filename=f"prevido_{job_id}.mp4",
        media_type="video/mp4"
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "app": "Prevido",
        "version": "1.4",
        "elevenlabs_configured": bool(settings.elevenlabs_api_key),
        "deepl_configured": bool(settings.deepl_api_key)
    }
