# 🎓 EduPulse AI – Smart Tutor

Turns lecture notes into practice quizzes and flashcards using Gemini,
with Groq and OpenRouter as fast backups.

## 🎥 Demo
[Watch the demo video]https://youtu.be/7JydOsG3S8Q

## Features
- 10-question multiple-choice quiz with scoring and explanations
- Active-recall flashcards
- Multi-AI fallback: providers run in parallel and the first valid response wins
- Auto-detects available models, so retired models don't break the app

## Tech stack
Python, Streamlit, Google Gemini API, Groq API, OpenRouter API

## Run locally
1. pip install -r requirements.txt
2. streamlit run app.py
3. Paste at least one API key in the sidebar.

## Notes
API keys are entered in the sidebar or read from environment variables. Never commit your keys.