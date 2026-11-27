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

# Mapping our language codes to translator / ElevenLabs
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

# Good multilingual voices from ElevenLabs (public voices)
# We pick a clear, natural voice. Can be improved later with voice cloning.
DEFAULT_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"  # Rachel - clear multilingual-friendly

def check_auth(request: Request):
    password = request.cookies.get("prevido_auth")
    return password == settings.app_password


def run_ffmpeg(cmd: list):
    """Run ffmpeg command and raise if it fails."""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg error: {result.stderr[:500]}")
    return result


def extract_audio(video_path: Path, audio_path: Path):
    """Extract audio from video as MP3."""
    run_ffmpeg([
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "libmp3lame", "-ar", "44100", "-ac", "1",
        str(audio_path)
    ])


def replace_audio(video_path: Path, new_audio_path: Path, output_path: Path):
    """Replace audio track in video with new audio (keeps original video stream)."""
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
    """
    Transcribe audio using ElevenLabs Speech-to-Text.
    Falls back to a simple message if it fails.
    """
    if not settings.elevenlabs_api_key:
        raise RuntimeError("ELEVENLABS_API_KEY nije postavljen")

    client = ElevenLabs(api_key=settings.elevenlabs_api_key)

    try:
        with open(audio_path, "rb") as f:
            # ElevenLabs speech-to-text
            result = client.speech_to_text.convert(
                model_id="scribe_v1",
                file=f,
            )
        # result can be object or dict depending on SDK version
        if hasattr(result, "text"):
            return result.text.strip()
        if isinstance(result, dict) and "text" in result:
            return result["text"].strip()
        return str(result).strip()
    except Exception as e:
        # Fallback: try older / alternative endpoint style
        try:
            with open(audio_path, "rb") as f:
                audio_data = f.read()
            async with httpx.AsyncClient(timeout=120) as http:
                resp = await http.post(
                    "https://api.elevenlabs.io/v1/speech-to-text",
                    headers={"xi-api-key": settings.elevenlabs_api_key},
                    files={"file": ("audio.mp3", audio_data, "audio/mpeg")},
                    data={"model_id": "scribe_v1"},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("text", "").strip()
                raise RuntimeError(f"STT failed: {resp.status_code} {resp.text[:300]}")
        except Exception as e2:
            raise RuntimeError(f"Speech-to-text nije uspio: {e} | {e2}")


def translate_text(text: str, target_lang: str) -> str:
    """Translate text to target language using GoogleTranslator."""
    if not text.strip():
        return text
    target = LANG_MAP.get(target_lang, target_lang)
    try:
        translated = GoogleTranslator(source="auto", target=target).translate(text)
        return translated or text
    except Exception as e:
        raise RuntimeError(f"Prijevod nije uspio: {e}")


def text_to_speech(text: str, output_audio_path: Path, target_lang: str):
    """Generate speech with ElevenLabs (good quality multilingual)."""
    if not settings.elevenlabs_api_key:
        raise RuntimeError("ELEVENLABS_API_KEY nije postavljen")

    client = ElevenLabs(api_key=settings.elevenlabs_api_key)

    # Use a strong multilingual model
    audio = client.text_to_speech.convert(
        text=text,
        voice_id=DEFAULT_VOICE_ID,
        model_id="eleven_multilingual_v2",
        output_format="mp3_44100_128",
    )

    with open(output_audio_path, "wb") as f:
        for chunk in audio:
            if chunk:
                f.write(chunk)


async def process_video(input_path: Path, output_path: Path, target_lang: str):
    """Full pipeline: extract → transcribe → translate → TTS → replace audio."""
    job_id = input_path.stem
    temp_audio = UPLOAD_DIR / f"{job_id}_orig.mp3"
    temp_tts = UPLOAD_DIR / f"{job_id}_tts.mp3"

    try:
        # 1. Extract audio
        extract_audio(input_path, temp_audio)

        # 2. Transcribe
        original_text = await transcribe_audio(temp_audio)
        if not original_text:
            raise RuntimeError("Nije detektiran govor u videu")

        # 3. Translate
        translated_text = translate_text(original_text, target_lang)

        # 4. Text to Speech
        text_to_speech(translated_text, temp_tts, target_lang)

        # 5. Replace audio in video
        replace_audio(input_path, temp_tts, output_path)

    finally:
        # Cleanup temp files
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
        await process_video(input_path, output_path, target_lang)
        message = "Video je uspješno preveden!"
        status = "completed"
    except Exception as e:
        # If processing fails, still allow download of original as fallback? 
        # Better to report error.
        shutil.copy(input_path, output_path)  # fallback
        message = f"Obrada nije uspjela: {str(e)[:200]}. Skinut je originalni video."
        status = "error"

    return {
        "job_id": job_id,
        "status": status,
        "message": message,
        "download_url": f"/download/{job_id}"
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
        "elevenlabs_configured": bool(settings.elevenlabs_api_key)
    }
