# Nova — Interactive AI & Rule-Based Chatbot

An interactive conversational chatbot combining **rule-based NLP** (`if-else` guards + regex intent matching), a built-in **TF-IDF + reflective human-like offline engine**, and optional **Google Gemini (`gemini-helium`)** or **local Ollama** AI models—so every single message receives a natural, human-like reply.

## Project Structure

```text
.
├── chatbot/
│   ├── __init__.py          # Package exports
│   ├── ai_provider.py       # Google Gemini, local Ollama, and auto-fallback router
│   ├── conversational.py    # Offline TF-IDF topic matcher + reflective human dialogue
│   ├── engine.py            # Hybrid engine (utility rules + AI + conversation memory)
│   └── rules.py             # Regex rules & handlers (name memory, math, time, date, jokes)
├── templates/
│   └── index.html           # Interactive Web UI (typing indicator, personas, voice, AI settings)
├── tests/
│   └── test_chatbot.py      # Unit & HTTP endpoint tests
├── main.py                  # Interactive CLI with slash commands
├── web_app.py               # Local HTTP server (auto-selects free port from 8050)
├── requirements.txt         # Optional Gemini SDK dependency (already installed)
└── README.md
```

## AI Model Options

1. **Auto / Smart Offline NLP (Works immediately with zero API key)**
   - Uses TF-IDF cosine-similarity topic matching + pronoun-reflecting dialogue + persona styling so every message gets a natural, conversational reply.
2. **Google Gemini (`gemini-helium`, `gemini-4-neon`, `gemini-3.5-flash-lite`)**
   - Uses `google-genai` Interactions API with `previous_interaction_id` for multi-turn memory.
   - Set `GEMINI_API_KEY` in your environment **or** click **⚙ AI Model** in the web UI to paste your key for the session.
3. **Local Ollama**
   - Switch to **Local Ollama** in **⚙ AI Model** (or `--provider ollama` in CLI) to chat with local models such as `llama3.2`.

## How to Run

### 1. Interactive Web UI
```powershell
python web_app.py
```
Open the printed URL (by default `http://127.0.0.1:8050`). Features include:
- **Personas**: `Friendly`, `Witty`, `Empathetic`, `Mentor`
- **Typing indicator** & **dynamic follow-up suggestion chips**
- **Voice input (Mic)** & **Voice replies (Speaker)** in supported browsers
- **AI Model settings modal** & **Chat transcript export**

### 2. Interactive CLI
```powershell
python main.py
```
Useful flags: `--persona witty`, `--provider gemini`, `--show-intent`, `--once "Hello!"`.

### 3. Run Unit Tests
```powershell
python -m unittest discover -s tests -v
```
