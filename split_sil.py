from pydub import AudioSegment
from pydub.silence import split_on_silence
import os

INPUT_FILE = "merged.wav"
OUTPUT_DIR = "dataset_main"

os.makedirs(OUTPUT_DIR, exist_ok=True)

audio = AudioSegment.from_file(INPUT_FILE)

chunks = split_on_silence(
    audio,
    min_silence_len=500,
    silence_thresh=audio.dBFS - 16,
    keep_silence=200
)

TARGET_MIN = 5 * 1000      # 5 sec
TARGET_MAX = 8 * 1000      # 8 sec
MAX_ALLOWED = 12 * 1000    # Don't create clips longer than this

save_index = 0
buffer = AudioSegment.empty()

for chunk in chunks:

    # Add a small pause if buffer already has speech
    if len(buffer) > 0:
        buffer += AudioSegment.silent(duration=150)

    buffer += chunk

    # If buffer reached ideal duration, save it
    if TARGET_MIN <= len(buffer) <= TARGET_MAX:
        buffer.export(
            os.path.join(OUTPUT_DIR, f"clip_{save_index:04d}.wav"),
            format="wav"
        )
        print(f"Saved clip_{save_index:04d}.wav ({len(buffer)/1000:.2f}s)")
        save_index += 1
        buffer = AudioSegment.empty()

    # If buffer became too long, save it anyway
    elif len(buffer) > MAX_ALLOWED:
        buffer.export(
            os.path.join(OUTPUT_DIR, f"clip_{save_index:04d}.wav"),
            format="wav"
        )
        print(f"Saved long clip_{save_index:04d}.wav ({len(buffer)/1000:.2f}s)")
        save_index += 1
        buffer = AudioSegment.empty()

# Save remaining buffer if it's useful
if len(buffer) >= 3000:
    buffer.export(
        os.path.join(OUTPUT_DIR, f"clip_{save_index:04d}.wav"),
        format="wav"
    )
    print(f"Saved final clip_{save_index:04d}.wav ({len(buffer)/1000:.2f}s)")