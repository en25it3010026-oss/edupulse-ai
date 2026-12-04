import html
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import streamlit as st
from google import genai
from google.genai import types

# ---------------------------------------------------------------- Page setup
st.set_page_config(page_title="EduPulse AI | Smart Tutor", page_icon="🎓", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #0e1117; }
    .quiz-container {
        background: #111827; border-left: 4px solid #10b981;
        padding: 15px; border-radius: 4px; margin-bottom: 10px;
    }
    .flashcard-box {
        background: #1f2937; border: 2px solid #3b82f6; border-radius: 8px;
        padding: 20px; margin-bottom: 8px;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,.1), 0 2px 4px -1px rgba(0,0,0,.06);
    }
    .flashcard-title { color: #60a5fa; font-weight: 700; font-size: 1.1rem; margin-bottom: 8px; }
    .correct-alert {
        background-color: rgba(16,185,129,.15); border: 1px solid #10b981;
        border-radius: 6px; padding: 12px; margin: 8px 0; color: #10b981;
    }
    .wrong-alert {
        background-color: rgba(239,68,68,.15); border: 1px solid #ef4444;
        border-radius: 6px; padding: 12px; margin: 8px 0; color: #f87171;
    }
    .explanation-box {
        background-color: #1f2937; border-left: 3px solid #60a5fa; padding: 10px;
        border-radius: 0 4px 4px 0; font-size: .95rem; color: #d1d5db; margin-top: 5px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🎓 EduPulse AI — Advanced Smart Tutor Platform")
st.markdown("##### *An Intelligent Autonomous Study Desk Engine with Multi-AI Fallback*")
st.write("---")

# ------------------------------------------------------------------- Sidebar
st.sidebar.markdown("# 🎓")
st.sidebar.title("EduPulse Control Panel")

gemini_key = st.sidebar.text_input(
    "Gemini API Key:", type="password", value=os.getenv("GEMINI_API_KEY", "")
).strip()
st.sidebar.markdown("[🔑 Get Gemini key](https://aistudio.google.com/apikey)")

st.sidebar.markdown("---")
st.sidebar.markdown("**⚡ Backup AI (optional, makes quizzes instant)**")
groq_key = st.sidebar.text_input(
    "Groq API Key:", type="password", value=os.getenv("GROQ_API_KEY", "")
).strip()
st.sidebar.markdown("[🔑 Get free Groq key](https://console.groq.com/keys)")
openrouter_key = st.sidebar.text_input(
    "OpenRouter API Key:", type="password", value=os.getenv("OPENROUTER_API_KEY", "")
).strip()
st.sidebar.markdown("[🔑 Get OpenRouter key](https://openrouter.ai/keys)")

with st.sidebar.expander("⚙️ Advanced: model names (leave blank = auto-detect)"):
    gemini_model_override = st.text_input("Gemini model", value="")
    groq_model_override = st.text_input("Groq model", value="")
    openrouter_model_override = st.text_input("OpenRouter model", value="")

# ------------------------------------------------------------------- Layout
left_panel, right_panel = st.columns([1, 1.2], gap="large")

with left_panel:
    st.subheader("📚 Step 1: Input Study Material")
    notes_text = st.text_area(
        "Paste your engineering lecture notes, course syllabus text, or preparation goals below:",
        height=320,
        placeholder="Example: Sequential logic circuits require flip-flops for state transitions...",
    )
    st.subheader("🛠️ Step 2: Choose Engine Mode")
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        generate_quiz_btn = st.button("📝 Generate Practice Quiz", use_container_width=True)
    with col_b2:
        generate_flash_btn = st.button("📇 Generate Sharp Flashcards", use_container_width=True)

# ------------------------------------------------------------- JSON helpers
def parse_json_list(raw):
    """Extract a list of items from model output, tolerating fences and wrappers."""
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        for opener, closer in (("{", "}"), ("[", "]")):
            s, e = text.find(opener), text.rfind(closer)
            if s != -1 and e > s:
                try:
                    data = json.loads(text[s:e + 1])
                    break
                except json.JSONDecodeError:
                    continue
    if data is None:
        raise ValueError("Model did not return valid JSON.")
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    if not isinstance(data, list) or not data:
        raise ValueError("Model returned no items.")
    return data


def clean_quiz(items):
    valid = []
    for q in items:
        if not isinstance(q, dict):
            continue
        opts = q.get("options")
        if not q.get("question") or not isinstance(opts, list) or len(opts) < 2:
            continue
        opts = [str(o) for o in opts]
        ans = str(q.get("answer", ""))
        if ans not in opts:
            low = ans.strip().lower()
            match = next((o for o in opts if o.strip().lower() == low), None)
            if match is None and low:
                match = next((o for o in opts if low in o.lower() or o.strip().lower() in low), None)
            if match is None and len(low) == 1 and low in "abcd":  # answer given as a letter
                idx = "abcd".index(low)
                match = opts[idx] if idx < len(opts) else None
            if match is None:
                continue
            ans = match
        valid.append({
            "question": str(q["question"]),
            "options": opts,
            "answer": ans,
            "explanation": str(q.get("explanation", "No explanation provided.")),
        })
    if len(valid) < 3:
        raise ValueError("Could not build a valid quiz from the response.")
    return valid


def clean_cards(items):
    cards = [
        {"front": str(c["front"]), "back": str(c["back"])}
        for c in items
        if isinstance(c, dict) and c.get("front") and c.get("back")
    ]
    if not cards:
        raise ValueError("No valid flashcards returned.")
    return cards


def esc(x):
    return html.escape(str(x))


# ------------------------------------------------------------ Gemini provider
FALLBACK_GEMINI_MODELS = ["gemini-flash-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite"]


def _version_key(name):
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
    ver = float(m.group(1)) if m else 0.0
    return (-ver, 1 if "lite" in name else 0)


def discover_gemini_models(client):
    """Ask Google which Flash models this key can actually use, newest first."""
    found = []
    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            actions = getattr(m, "supported_actions", None) or []
            if "flash" not in name or (actions and "generateContent" not in actions):
                continue
            if any(bad in name for bad in ("image", "tts", "live", "audio", "embedding",
                                           "thinking", "exp", "robotics", "computer")):
                continue
            found.append(name)
    except Exception:  # noqa: BLE001
        pass
    found = sorted(set(found), key=_version_key)[:4]
    return found + [m for m in FALLBACK_GEMINI_MODELS if m not in found]


def call_gemini(key, model_override, prompt, system):
    client = genai.Client(api_key=key)
    models = [model_override.strip()] if model_override.strip() else discover_gemini_models(client)
    last = None
    for model in models:
        for attempt in range(2):
            kwargs = dict(
                system_instruction=system,
                temperature=0.2,
                max_output_tokens=8192,
                response_mime_type="application/json",
            )
            if "2.5" in model:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            try:
                resp = client.models.generate_content(
                    model=model, contents=prompt, config=types.GenerateContentConfig(**kwargs)
                )
                if resp.text:
                    return resp.text, f"Gemini ({model})"
                last = "empty response"
                break
            except Exception as e:  # noqa: BLE001
                last = e
                msg = str(e)
                # Key/project problem: no point trying other models
                if "PERMISSION_DENIED" in msg or "API_KEY_INVALID" in msg or "401" in msg:
                    raise RuntimeError(f"Gemini key/project problem: {msg[:220]}")
                # Dead model: move to next model at once
                if any(t in msg for t in ("404", "NOT_FOUND", "400", "INVALID")):
                    break
                time.sleep(1.0)  # busy/overloaded: one quick retry
    raise RuntimeError(f"Gemini failed: {last}")


# ------------------------------------------ OpenAI-compatible providers (Groq, OpenRouter)
FALLBACK_GROQ_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
GROQ_PREFERENCE = ("llama-3.3-70b", "gpt-oss-120b", "gpt-oss-20b", "llama-3.1-8b",
                   "llama-4", "qwen", "kimi")
OPENROUTER_PREFERENCE = ("llama-3.3", "gpt-oss", "qwen", "gemma", "mistral", "deepseek", "llama")


def _rank(name, prefs):
    for i, p in enumerate(prefs):
        if p in name:
            return i
    return len(prefs)


def groq_models(key, override):
    """Groq models that actually exist for this key (auto-detected)."""
    if override.strip():
        return [override.strip()]
    try:
        r = requests.get("https://api.groq.com/openai/v1/models",
                         headers={"Authorization": f"Bearer {key}"}, timeout=15)
        r.raise_for_status()
        bad = ("whisper", "tts", "guard", "embed", "orpheus", "playai", "safeguard", "compound")
        ids = [m["id"] for m in r.json().get("data", [])
               if m.get("active", True) and not any(b in m["id"] for b in bad)]
        ids = sorted(ids, key=lambda x: _rank(x, GROQ_PREFERENCE))[:4]
        if ids:
            return ids
    except Exception:  # noqa: BLE001
        pass
    return FALLBACK_GROQ_MODELS


def openrouter_models(override):
    """Truly free OpenRouter models right now (auto-detected, price = 0)."""
    if override.strip():
        return [override.strip()]
    try:
        r = requests.get("https://openrouter.ai/api/v1/models", timeout=15)
        r.raise_for_status()
        free = []
        for m in r.json().get("data", []):
            p = m.get("pricing", {}) or {}
            if str(p.get("prompt")) in ("0", "0.0") and str(p.get("completion")) in ("0", "0.0"):
                mid = m.get("id", "")
                if mid and not any(b in mid for b in ("image", "vision", "audio", "embed")):
                    free.append(mid)
        free = sorted(set(free), key=lambda x: _rank(x, OPENROUTER_PREFERENCE))[:5]
        if free:
            return free
    except Exception:  # noqa: BLE001
        pass
    return ["openrouter/free"]


def call_openai_compatible(label, url, key, models, prompt, system, extra_headers=None):
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    headers.update(extra_headers or {})
    last = None
    for model in models:
        for json_mode in (True, False):  # some models don't support JSON mode: retry without
            body = {
                "model": model,
                "temperature": 0.2,
                "max_tokens": 6000,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            }
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            try:
                r = requests.post(url, headers=headers, json=body, timeout=60)
            except requests.RequestException as e:
                last = f"{model}: {e}"
                break
            if r.status_code == 200:
                try:
                    text = r.json()["choices"][0]["message"]["content"]
                except (KeyError, IndexError, ValueError, TypeError):
                    text = None
                if text:
                    return text, f"{label} ({model})"
                last = f"{model}: empty response"
                break
            last = f"{model} -> {r.status_code}: {r.text[:150]}"
            if r.status_code == 401:
                raise RuntimeError(f"{label}: invalid API key")
            if r.status_code == 400 and json_mode:
                continue  # retry same model without JSON mode
            break  # 404 / 429 / 5xx: try next model
    raise RuntimeError(f"{label} failed: {last}")


def generate_fast(prompt, system, validator):
    """Race all configured providers; first one that returns a VALID result wins."""
    jobs = []
    if gemini_key:
        jobs.append(lambda: call_gemini(gemini_key, gemini_model_override, prompt, system))
    if groq_key:
        jobs.append(lambda: call_openai_compatible(
            "Groq", "https://api.groq.com/openai/v1/chat/completions",
            groq_key, groq_models(groq_key, groq_model_override), prompt, system))
    if openrouter_key:
        jobs.append(lambda: call_openai_compatible(
            "OpenRouter", "https://openrouter.ai/api/v1/chat/completions",
            openrouter_key, openrouter_models(openrouter_model_override), prompt, system,
            {"HTTP-Referer": "https://edupulse.local", "X-Title": "EduPulse AI"}))

    def run(job):
        raw, source = job()
        return validator(parse_json_list(raw)), source

    errors = []
    pool = ThreadPoolExecutor(max_workers=len(jobs))
    futures = [pool.submit(run, j) for j in jobs]
    try:
        for fut in as_completed(futures):
            try:
                return fut.result()
            except Exception as e:  # noqa: BLE001
                errors.append(str(e))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    raise RuntimeError(" | ".join(errors) or "No provider available.")


# ------------------------------------------------------------ Main execution
MAX_CHARS = 12000

if not (gemini_key or groq_key or openrouter_key):
    with right_panel:
        st.info("🔑 Enter at least one API key (Gemini, Groq or OpenRouter) in the sidebar to start.")
elif not notes_text.strip():
    with right_panel:
        st.info("💡 Paste study notes in the text window to activate question generation.")
else:
    notes = notes_text.strip()[:MAX_CHARS]

    # ---- Quiz generation
    if generate_quiz_btn:
        with right_panel:
            with st.spinner("Generating your quiz..."):
                system = ("You are a precise engineering exam engine. "
                          "Output ONLY a valid JSON object. No markdown, no commentary.")
                prompt = f"""
Based on the following study text, generate exactly 10 unique multiple-choice questions.
Return ONLY a JSON object in this exact schema:
{{
  "items": [
    {{
      "question": "The question text",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": "The exact text of the correct option, copied from options",
      "explanation": "A short one-sentence explanation"
    }}
  ]
}}

Study Material:
{notes}
"""
                try:
                    data, source = generate_fast(prompt, system, clean_quiz)
                    st.session_state.quiz_data = data
                    st.session_state.quiz_id = uuid.uuid4().hex[:8]
                    st.session_state.submitted = False
                    st.session_state.mode = "quiz"
                    st.session_state.source = source
                except Exception as e:  # noqa: BLE001
                    st.error(f"All AI providers failed: {e}")

    # ---- Flashcard generation
    if generate_flash_btn:
        with right_panel:
            with st.spinner("Drafting active-recall cards..."):
                system = ("You are a concise study aid generator. "
                          "Output ONLY a valid JSON object.")
                prompt = f"""
Analyze these study notes and generate 5 highly optimized active recall cards.
Return ONLY a JSON object in this exact schema:
{{
  "items": [
    {{"front": "The core question or keyword", "back": "The concise answer summary"}}
  ]
}}

Study Material:
{notes}
"""
                try:
                    data, source = generate_fast(prompt, system, clean_cards)
                    st.session_state.flash_data = data
                    st.session_state.mode = "flashcards"
                    st.session_state.source = source
                except Exception as e:  # noqa: BLE001
                    st.error(f"All AI providers failed: {e}")

    # ---- Display panel
    with right_panel:
        mode = st.session_state.get("mode")
        if mode and st.session_state.get("source"):
            st.caption(f"⚡ Generated by {st.session_state.source}")

        # ===== QUIZ VIEW =====
        if mode == "quiz" and "quiz_data" in st.session_state:
            quiz = st.session_state.quiz_data
            qid = st.session_state.get("quiz_id", "x")
            submitted = st.session_state.get("submitted", False)

            st.subheader("✍️ Comprehensive Practice Examination")
            st.caption(f"Answer the {len(quiz)} questions below, then submit to see your score.")

            user_answers = {}
            for i, q in enumerate(quiz):
                st.markdown(
                    f"<div class='quiz-container'><strong>Question {i+1}:</strong> {esc(q['question'])}</div>",
                    unsafe_allow_html=True,
                )
                user_answers[i] = st.radio(
                    f"Options for Q{i+1}:",
                    options=q["options"],
                    key=f"q_{qid}_{i}",
                    index=None,
                    label_visibility="collapsed",
                    disabled=submitted,
                )
                if submitted:
                    if user_answers[i] == q["answer"]:
                        st.markdown(
                            f"<div class='correct-alert'>🚀 <strong>Outstanding!</strong> "
                            f"Correct answer: <em>\"{esc(q['answer'])}\"</em></div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        chosen = user_answers[i] if user_answers[i] else "No choice"
                        st.markdown(
                            f"<div class='wrong-alert'>⚠️ <strong>Keep learning!</strong> "
                            f"You selected <em>\"{esc(chosen)}\"</em>. "
                            f"The correct answer was <strong>\"{esc(q['answer'])}\"</strong>.</div>",
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        f"<div class='explanation-box'>💡 <strong>Explanation:</strong> "
                        f"{esc(q['explanation'])}</div>",
                        unsafe_allow_html=True,
                    )
                st.write("---")

            if not submitted:
                if st.button("Submit Examination Results", type="primary", use_container_width=True):
                    st.session_state.submitted = True
                    st.rerun()
            else:
                total = len(quiz)
                score = sum(1 for i, q in enumerate(quiz) if user_answers.get(i) == q["answer"])
                pct = int(score / total * 100)
                st.write("### 📊 Performance Analysis")
                st.metric(label="Overall Grade", value=f"{score} / {total}", delta=f"{pct}% Accuracy")
                if score == total:
                    st.success("🏆 Perfect score! Outstanding mastery of the material.")
                    st.balloons()
                elif pct >= 70:
                    st.info("👍 Great work! Review the explanations above to close the remaining gaps.")
                else:
                    st.warning("📖 Keep practising. Revisit your notes and try a fresh quiz.")
                if st.button("🔄 Retake this quiz", use_container_width=True):
                    st.session_state.quiz_id = uuid.uuid4().hex[:8]
                    st.session_state.submitted = False
                    st.rerun()

        # ===== FLASHCARD VIEW =====
        elif mode == "flashcards" and "flash_data" in st.session_state:
            st.subheader("📇 Active Recall Flashcards")
            st.caption("Try to answer from memory first, then reveal the back of the card.")
            for i, card in enumerate(st.session_state.flash_data):
                st.markdown(
                    f"<div class='flashcard-box'><div class='flashcard-title'>Card {i+1}</div>"
                    f"{esc(card['front'])}</div>",
                    unsafe_allow_html=True,
                )
                with st.expander("👀 Reveal answer"):
                    st.markdown(
                        f"<div class='explanation-box'>{esc(card['back'])}</div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.info("👈 Choose **Generate Practice Quiz** or **Generate Sharp Flashcards** to begin.")