from pathlib import Path
from pydub import AudioSegment

input_folder = Path("./audio_ogg")
output_folder = Path("./audio_wav")
output_folder.mkdir(exist_ok=True)

for ogg_file in input_folder.glob("*.ogg"):
    sound = AudioSegment.from_file(ogg_file, format="ogg")
    
    # Export as 16-bit PCM WAV (recommended format for RVC)
    wav_path = output_folder / f"{ogg_file.stem}.wav"
    sound.export(wav_path, format="wav")
    print(f"Converted: {ogg_file.name} -> {wav_path.name}")

print("✅ All files converted to .wav successfully!")