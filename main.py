"""
main.py
-------
Telegram Voice Bot that converts incoming voice notes using an RVC v2 model.
The voice conversion runs in an isolated subprocess (inference_worker.py).
"""

import asyncio
import logging
import os
import subprocess
import sys
import uuid
# pyrefly: ignore [missing-import]
from pydub import AudioSegment  # type: ignore
# pyrefly: ignore [missing-import]
import edge_tts  # type: ignore

# pyrefly: ignore [missing-import]
from dotenv import load_dotenv
# pyrefly: ignore [missing-import]
from telegram import Update
# pyrefly: ignore [missing-import]
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ── Setup ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TELEGRAM_BOT_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN is not set in the .env file")

INPUT_DIR  = "downloads"
OUTPUT_DIR = "output"
MODELS_DIR = "models"
os.makedirs(INPUT_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Python interpreter in THIS venv (Python 3.11)
PYTHON_EXECUTABLE = sys.executable
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference_worker.py")


# ── Voice conversion via subprocess ─────────────────────────────────────────
def run_rvc_voice_conversion(input_audio_path: str, output_audio_path: str) -> str:
    """
    Spawns inference_worker.py as a subprocess.
    Returns path to the converted .wav file, raises RuntimeError on failure.
    """
    logging.info(f"Spawning inference worker: {input_audio_path} -> {output_audio_path}")

    env = os.environ.copy()
    num_threads = os.getenv("NUM_THREADS", "2")
    env["OMP_NUM_THREADS"] = num_threads
    env["MKL_NUM_THREADS"] = num_threads
    env["OPENBLAS_NUM_THREADS"] = num_threads
    env["NUM_THREADS"] = num_threads
    env["F0_METHOD"] = os.getenv("F0_METHOD", "rmvpe")

    try:
        result = subprocess.run(
            [PYTHON_EXECUTABLE, WORKER_SCRIPT, input_audio_path, output_audio_path],
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
        )
    except subprocess.TimeoutExpired:
        logging.error(f"Inference worker timed out after 600 seconds: {input_audio_path}")
        raise RuntimeError("Voice conversion timed out (took longer than 10 minutes). Please try a shorter voice note.")

    if result.stdout:
        for line in result.stdout.strip().splitlines():
            logging.info(f"[worker] {line}")
    if result.stderr:
        for line in result.stderr.strip().splitlines():
            logging.warning(f"[worker stderr] {line}")

    if result.returncode == 0 and os.path.exists(output_audio_path) and os.path.getsize(output_audio_path) > 0:
        return output_audio_path

    raise RuntimeError(
        f"Inference worker exited with code {result.returncode}. "
        f"stderr: {result.stderr[-500:] if result.stderr else '(none)'}"
    )


# ── Telegram handlers ────────────────────────────────────────────────────────
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Voice Bot Ready! Send me a voice note or send me some text and I'll convert it to dad's voice 🎙️"
    )


async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Converts text to speech, converts to WAV, runs RVC conversion, and sends it back."""
    chat_id = update.message.chat_id
    text_content = update.message.text
    logging.info(f"Received text: '{text_content}'")

    status_msg = await update.message.reply_text("Generating TTS and converting to dad's voice... ⏳")

    # Generate unique filenames to avoid conflict
    file_id = str(uuid.uuid4())
    temp_mp3 = os.path.join(INPUT_DIR, f"{file_id}_tts.mp3")
    temp_wav = os.path.join(INPUT_DIR, f"{file_id}_tts.wav")
    out_wav = os.path.join(OUTPUT_DIR, f"{file_id}_tts_converted.wav")

    try:
        # 1. Generate text to speech using edge-tts (male voice)
        logging.info(f"Generating edge-tts: {text_content} -> {temp_mp3}")
        communicate = edge_tts.Communicate(text_content, "en-US-GuyNeural")
        await communicate.save(temp_mp3)

        # 2. Convert MP3 to WAV using pydub
        logging.info(f"Converting MP3 to WAV: {temp_mp3} -> {temp_wav}")
        sound = await asyncio.get_event_loop().run_in_executor(
            None, lambda: AudioSegment.from_file(temp_mp3, format="mp3")
        )
        await asyncio.get_event_loop().run_in_executor(
            None, lambda: sound.export(temp_wav, format="wav")
        )

        # 3. Run RVC voice conversion
        converted_audio = await asyncio.get_event_loop().run_in_executor(
            None, run_rvc_voice_conversion, temp_wav, out_wav
        )

        await status_msg.delete()

        # 4. Send the WAV file back to the user
        with open(converted_audio, "rb") as voice_file:
            await context.bot.send_voice(chat_id=chat_id, voice=voice_file)

        logging.info("Text-to-voice conversion complete and sent successfully.")

    except Exception as e:
        logging.error(f"Text-to-voice conversion failed: {e}", exc_info=True)
        try:
            await status_msg.delete()
        except Exception:
            pass
        await update.message.reply_text(f"❌ Failed to convert text to voice: {str(e)}")

    finally:
        # Clean up all temporary files
        for path in (temp_mp3, temp_wav, out_wav):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception as e:
                    logging.warning(f"Failed to remove temp file {path}: {e}")


async def handle_voice_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Downloads voice note, converts .ogg to .wav, runs conversion, sends back .wav."""
    chat_id    = update.message.chat_id
    voice_note = update.message.voice

    # Generate unique filenames to avoid conflict
    file_id = str(uuid.uuid4())
    download_path = os.path.join(INPUT_DIR, f"{file_id}.ogg")
    input_wav_path = os.path.join(INPUT_DIR, f"{file_id}.wav")
    output_wav_path = os.path.join(OUTPUT_DIR, f"{file_id}_converted.wav")

    file_info = await context.bot.get_file(voice_note.file_id, read_timeout=60)
    await file_info.download_to_drive(download_path)
    logging.info(f"Voice note downloaded to: {download_path}")

    status_msg = await update.message.reply_text("Converting to dad's voice... ⏳")

    try:
        # 1. Convert OGG to WAV using pydub
        logging.info(f"Converting OGG to WAV: {download_path} -> {input_wav_path}")
        sound = await asyncio.get_event_loop().run_in_executor(
            None, lambda: AudioSegment.from_file(download_path, format="ogg")
        )
        await asyncio.get_event_loop().run_in_executor(
            None, lambda: sound.export(input_wav_path, format="wav")
        )

        # 2. Run RVC voice conversion
        converted_audio = await asyncio.get_event_loop().run_in_executor(
            None, run_rvc_voice_conversion, input_wav_path, output_wav_path
        )

        await status_msg.delete()

        # 3. Send the WAV file back to the user
        with open(converted_audio, "rb") as voice_file:
            await context.bot.send_voice(chat_id=chat_id, voice=voice_file)

        logging.info("Voice conversion complete and sent successfully.")

    except Exception as e:
        logging.error(f"Voice conversion failed: {e}", exc_info=True)
        try:
            await status_msg.delete()
        except Exception:
            pass
        await update.message.reply_text(f"❌ Failed to convert voice: {str(e)}")

    finally:
        # Clean up all temporary files
        for path in (download_path, input_wav_path, output_wav_path):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception as e:
                    logging.warning(f"Failed to remove temp file {path}: {e}")


# ── Entry point ──────────────────────────────────────────────────────────────
def main():
    logging.info("Starting Telegram Voice Bot Server...")

    app = (
        ApplicationBuilder()
        .token(TELEGRAM_BOT_TOKEN)
        .connect_timeout(30.0)
        .read_timeout(60.0)
        .write_timeout(60.0)
        .pool_timeout(30.0)
        .get_updates_read_timeout(60.0)
        .build()
    )

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_text_message))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice_message))

    app.run_polling()


if __name__ == "__main__":
    main()