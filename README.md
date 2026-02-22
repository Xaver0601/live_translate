# Live Translator
**A simple proof-of-concept for a AI-powered live translation pipeline.**

## Dependencies
- Whisper.cpp (for speech recognition and transcription)
- Some LLM (e.g. llama.cpp server) for translation
- Kokoro (for TTS in English; higher quality)
- Piper (for TTS in other languages; more languages supported)
- Python 3.9-3.12 (3.13+ not supported by Kokoro)

## main.py
- Reads audio input from a microphone and transcribes it using Whisper.
- Translates the transcribed text using a LLM (e.g. llama.cpp server).
- Generates speech output using either Kokoro (for English) or Piper (for other languages).

---