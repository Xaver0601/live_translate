from dotenv import load_dotenv
import numpy as np
import pyaudio
import wave
import time
import subprocess
import urllib.request
import json
import os
from kokoro_onnx import Kokoro
from piper import PiperVoice

load_dotenv()

# --- Configuration ---
WHISPER_EXECUTABLE = os.getenv('WHISPER_EXECUTABLE')
WHISPER_MODEL = os.getenv('WHISPER_MODEL')
LLAMA_SERVER_URL = os.getenv('LLAMA_SERVER_URL')
SOURCE_LANGUAGE = 'German'
TARGET_LANGUAGE = 'English'
PIPER_MODELS_DIR = {'Turkish': os.getenv('PIPER_MODEL_TURKISH_PATH', None),
                    'Russian': os.getenv('PIPER_MODEL_RUSSIAN_PATH', None)}
PIPER_MODEL_PATH = PIPER_MODELS_DIR.get(TARGET_LANGUAGE, None)

KOKORO_MODEL_PATH = os.getenv('KOKORO_MODEL_PATH')
KOKORO_VOICES_PATH = os.getenv('KOKORO_VOICES_PATH')

# Index of audio input/output device, 'None' will use the system default
INPUT_DEVICE_INDEX = None
OUTPUT_DEVICE_INDEX = None

CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000  # Whisper expects 16kHz
THRESHOLD = 1300       # Adjust based on microphone sensitivity, lower is more sensitive
SILENCE_LIMIT = 1.0   # Seconds of silence to trigger save
MAX_RECORD_TIME = 20  # Max seconds per file
BAR_WIDTH = 30        # Width of the visual meter

temp_infile = 'temp_input.wav'
temp_transcribed = 'temp_transcription.txt'
temp_translated = 'temp_translation.txt'
temp_output = 'temp_output.wav'

# Preload TTS models, use kokoro for English and piper for other languages.
if TARGET_LANGUAGE == 'English':
  kokoro = Kokoro(model_path=KOKORO_MODEL_PATH, voices_path=KOKORO_VOICES_PATH)
else:
  piper = PiperVoice.load(f'{PIPER_MODEL_PATH}')

def record_audio():
  p = pyaudio.PyAudio()
  stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                  input=True, input_device_index=INPUT_DEVICE_INDEX, frames_per_buffer=CHUNK)

  frames = []
  silent_chunks = 0
  start_time = time.time()
  has_speech = False

  try:
    while True:
      data = stream.read(CHUNK, exception_on_overflow=False)
      frames.append(data)

      # Calculate volume, use int64 to prevent overflow when squaring
      audio_data = np.frombuffer(data, dtype=np.int16)
      rms = int(np.sqrt(np.mean(audio_data.astype(np.int64)**2))) * 10 if len(audio_data) > 0 else 0

      if rms > THRESHOLD:
        has_speech = True

      # --- Visual Meter ---
      # Normalize RMS to the bar width
      meter_level = int((rms / 2000) * BAR_WIDTH)  # 2000 is a typical 'loud' peak
      meter_level = min(meter_level, BAR_WIDTH)

      bar = '█' * meter_level + '-' * (BAR_WIDTH - meter_level)
      status = 'SILENT' if rms < THRESHOLD else 'TALKING'
      # \r to overwrite the same line in the terminal
      print(f'\r[{bar}] RMS: {int(rms):<5} | {status}', end='')

      # --- Silence/Timer Logic ---
      if rms < THRESHOLD:
        silent_chunks += 1
      else:
        silent_chunks = 0

      silence_duration = (silent_chunks * CHUNK) / RATE
      elapsed_time = time.time() - start_time

      if (len(frames) > RATE / CHUNK) and (silence_duration > SILENCE_LIMIT or elapsed_time > MAX_RECORD_TIME):
        if has_speech:
          break
        else:
          # Reset if max time reached but no speech
          frames = []
          start_time = time.time()
          silent_chunks = 0
          has_speech = False

  except Exception as e:
    print(f'\n[ERROR] Recording failed: {e}')
  finally:
    stream.stop_stream()
    stream.close()
    p.terminate()

  print(f'\n[SAVING] Break detected. Saving audio...')
  with wave.open(temp_infile, 'wb') as wf:
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(p.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))

def transcribe():
  # --- Transcribe with Whisper ---
  try:
    with open(temp_transcribed, 'w', encoding='utf-8') as outfile:
      # -nt disables timestamps in the output, -l de sets input language to German
      subprocess.run([WHISPER_EXECUTABLE, '-m', WHISPER_MODEL, '-f', temp_infile, '-nt', '-l', 'de'], stdout=outfile, stderr=subprocess.DEVNULL, check=True)
  except FileNotFoundError:
    print(f'[ERROR] Could not find whisper executable at: {WHISPER_EXECUTABLE}')
  except subprocess.CalledProcessError as e:
    print(f'[ERROR] Whisper failed with return code {e.returncode}')

def translate():
  try:
    with open(temp_transcribed, 'r', encoding='utf-8') as infile:
      text_to_translate = infile.read().strip()

    print(f'Original: {text_to_translate}')
    # skip if empty or first symbol is a '[' (Whisper transcribes inaudible parts as [noise], [music], etc.)
    if not text_to_translate or text_to_translate.startswith('['):
      print("[SKIP] Transcription was empty or started with '['.")
      return

    # Construct the prompt for the LLM
    prompt = (
        f'Task: Translate the following {SOURCE_LANGUAGE} text into {TARGET_LANGUAGE} exactly. Do not provide notes or explanations.\n'
        f'Input: {text_to_translate}\n'
        f'Translation:'
    )

    data = {
        'prompt': prompt,
        'n_predict': 100,  # Reduce max tokens to prevent long ramblings
        'temperature': 0.1,
        'stop': ['\n', 'Note:', '(Note:']  # Stop at newlines or if it starts adding notes
    }

    req = urllib.request.Request(
        LLAMA_SERVER_URL,
        data=json.dumps(data).encode('utf-8'),
        headers={'Content-Type': 'application/json'}
    )

    with urllib.request.urlopen(req) as response:
      result = json.loads(response.read().decode('utf-8'))
      translated_text = result.get('content', '')

      # Save translation
      with open(temp_translated, 'w', encoding='utf-8') as outfile:
        outfile.write(translated_text.strip())
        print(f'Translated: {translated_text.strip()}')
        # print(f'[SAVED] Translation saved to {temp_translated}')
  except urllib.error.URLError:
    print(f'[ERROR] Could not connect to Llama server at {LLAMA_SERVER_URL}')
  except Exception as e:
    print(f'[ERROR] Translation failed: {e}')

def create_tts():
  try:
    with open(temp_translated, 'r', encoding='utf-8') as infile:
      translated_text = infile.read().strip()

    if TARGET_LANGUAGE == 'English':
      # print(f'[TTS] Generating audio with Kokoro...')
      audio, sampleRate = kokoro.create(translated_text.strip(), kokoro.get_voice_style('af_sarah'), speed=1.0)
      audio_int16 = (audio * 32767).astype(np.int16)  # convert float32 to int16 for WAV format
      with wave.open(temp_output, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sampleRate)
        wav_file.writeframes(audio_int16.tobytes())
    else:
      # print(f'[TTS] Generating audio with Piper...')
      with wave.open(temp_output, 'wb') as wav_file:
        piper.synthesize_wav(translated_text.strip(), wav_file)
  except Exception as e:
    print(f'[ERROR] TTS generation failed: {e}')

def play_tts():
  try:
    wf = wave.open(temp_output, 'rb')
    p_out = pyaudio.PyAudio()
    stream_out = p_out.open(format=p_out.get_format_from_width(wf.getsampwidth()),
                            channels=wf.getnchannels(),
                            rate=wf.getframerate(),
                            output=True,
                            output_device_index=OUTPUT_DEVICE_INDEX)

    # Read data in chunks
    data = wf.readframes(1024)
    while len(data) > 0:
      stream_out.write(data)
      data = wf.readframes(1024)
  except Exception as e:
    print(f'[ERROR] Playback failed: {e}')
  finally:
    stream_out.stop_stream()
    stream_out.close()
    p_out.terminate()
    wf.close()

if __name__ == '__main__':
  print('Starting Voice Capture. Press Ctrl+C to stop the program.')
  try:
    while True:
      record_audio()
      transcribe()
      translate()
      create_tts()
      play_tts()
  except KeyboardInterrupt:
    print('\nProgram stopped by user.')
