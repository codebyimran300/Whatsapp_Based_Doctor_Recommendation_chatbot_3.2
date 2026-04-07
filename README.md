# 🏥 Nagaland Pre-Hospital Triage & Healthcare Navigation Chatbot

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Twilio](https://img.shields.io/badge/Twilio-WhatsApp-F22F46?style=for-the-badge&logo=twilio&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-40%2F40%20Passing-brightgreen?style=for-the-badge)

**A stateful WhatsApp-based pre-hospital triage assistant for the Nagaland region.**  
Profiles patients, maps symptoms to medical specialties via an inline-trained ML model,  
and recommends the nearest doctors from a real Nagaland healthcare directory.

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Datasets](#-datasets)
- [Conversation Flow](#-conversation-flow)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Running the Server](#-running-the-server)
- [Connecting to WhatsApp (Twilio)](#-connecting-to-whatsapp-twilio)
- [Testing](#-testing)
- [API Endpoints](#-api-endpoints)
- [Sample Conversation](#-sample-conversation)
- [Emergency Protocol](#-emergency-protocol)
- [Constraints & Guardrails](#-constraints--guardrails)
- [Tech Stack](#-tech-stack)

---

## 🌟 Overview

This chatbot acts as a **digital healthcare receptionist** on WhatsApp. It guides patients through a structured 5-step triage interview, uses a machine learning model to determine the most relevant medical specialties, and recommends local doctors ranked by proximity and experience — all without diagnosing any condition.

> **BCA Final Year Project**

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **Stateful Conversations** | 5-state FSM ensures each user's session is tracked independently |
| 🧠 **Inline ML Classifier** | TF-IDF + Random Forest trained at startup from `Healthcare.csv` (25K records) |
| 📍 **Geospatial Ranking** | Haversine distance ranking across 332 doctors in 17 Nagaland districts |
| 🩺 **ATRA Compliance** | Always returns exactly 3 standardised specialties per patient profile |
| 🚨 **Emergency Bypass** | Life-threatening keywords immediately route to emergency services (112) |
| 👶 **Demographic Boosters** | Age < 18 → Pediatrics; Female + abdominal pain → OB/GYN weighting |
| 🔄 **Auto Session Reset** | Sessions expire after 30 minutes; restart with "hi", "hello", or "restart" |
| ✅ **No External AI APIs** | Zero cost — all classification runs locally on your machine |

---

## 🏛️ Architecture

```
WhatsApp User
     │ (sends message)
     ▼
Twilio WhatsApp API ──── POST /webhook ────► FastAPI App (main.py)
                                                    │
                              ┌─────────────────────┤
                              │                     │
                        SessionManager        ATRAClassifier
                        (FSM per user)        (TF-IDF + RF)
                              │                     │
                        ConversationState      DoctorRanker
                        (5-state FSM)         (Haversine + Experience)
                              │
                        ResponseBuilder
                              │
                         TwiML Reply ──────────────► WhatsApp User
```

---

## 📁 Project Structure

```
chatbot3.2/
├── app/
│   ├── __init__.py             # Package init
│   ├── main.py                 # FastAPI app + Twilio webhook dispatcher
│   ├── session_manager.py      # Thread-safe FSM session store (TTL: 30 min)
│   ├── classifier.py           # ATRA ML pipeline (trains from Healthcare.csv)
│   ├── doctor_ranker.py        # Geospatial doctor recommendation engine
│   ├── response_builder.py     # WhatsApp message templates + input parsers
│   └── emergency.py            # Emergency keyword detection (18 regex patterns)
│
├── datasets/
│   ├── disease/
│   │   └── Healthcare.csv                          # 25,001 patient records
│   └── doctors/
│       └── Nagaland Doctors Dataset - Sheet1.csv   # 332 Nagaland doctors
│
├── tests/
│   ├── __init__.py
│   ├── test_classifier.py      # 8 ATRA ML tests
│   ├── test_doctor_ranker.py   # 10 ranker + geospatial tests
│   ├── test_session.py         # 9 FSM state + thread-safety tests
│   └── test_e2e.py             # 13 end-to-end conversation tests
│
├── .env                        # Twilio credentials (fill in before running)
├── requirements.txt            # Python dependencies
├── run.py                      # Application entry point
└── README.md                   # This file
```

---

## 📊 Datasets

### `Healthcare.csv`
| Column | Description |
|---|---|
| `Patient_ID` | Unique identifier |
| `Age` | Patient age (0–90) |
| `Gender` | Male / Female / Other |
| `Symptoms` | Comma-separated symptom list (30 unique types) |
| `Symptom_Count` | Number of symptoms |
| `Disease` | Internal label (⚠️ **never shown to users**) |

> Used **internally only** by the ML classifier. The `Disease` column is strictly a training label and is never exposed through the chatbot.

### `Nagaland Doctors Dataset - Sheet1.csv`
| Column | Description |
|---|---|
| `Doctor_Name` | Full doctor name |
| `Standardized_Specialty` | Medical specialty |
| `Experience_Years` | Years of experience |
| `Hospital_Name` | Affiliated hospital/clinic |
| `City_District` | Nagaland district |
| `State` | Nagaland |
| `Latitude` / `Longitude` | GPS coordinates for distance ranking |

> Covers **30+ districts** including Dimapur, Kohima, Mokokchung, Mon, Tuensang, Wokha, Phek, Kiphire, Zunheboto, Longleng, Peren, and more.

---

## 💬 Conversation Flow

```
User contacts chatbot
        │
        ├─── Contains emergency keywords? ──YES──► 🚨 Send emergency message (call 112)
        │
        NO
        │
[State: GREETING]
  Bot: "Describe your symptoms"
        │
[State: GATHERING_AGE]
  Bot: "What is your age?"
        │
[State: GATHERING_GENDER]
  Bot: "What is your gender?"
  ↓ (ML runs here — TF-IDF + RF → disease → specialty mapping)
  Bot: "Your top 3 specialists are: ..."
        │
[State: GATHERING_LOCATION]
  Bot: "Which district are you in?"
        │
[State: DONE]
  Bot: "Here are your top doctors near [city]: ..."
        │
  (Auto-resets on next message → back to GREETING)
```

**Input Validation:**
- Invalid age → re-prompts for a numeric value
- Unknown gender → re-prompts with Male / Female / Other options
- Unknown district → re-prompts with a list of valid Nagaland districts

---

## 🚀 Installation

### Prerequisites
- Python **3.10 or higher**
- A [Twilio account](https://www.twilio.com/) connected to WhatsApp (either a live sender or the WhatsApp Sandbox)
- [ngrok](https://ngrok.com/) (to expose your local server to the internet)

### 1. Clone or download the project

```bash
cd d:\chatbot3.2
```

### 2. Create and activate a virtual environment

It is highly recommended to use a virtual environment. On Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt --prefer-binary
```

> The `--prefer-binary` flag ensures pre-built wheels are used, avoiding compilation issues on Windows.

---

## ⚙️ Configuration

Edit the `.env` file in the project root:

```env
# Twilio Credentials
# Get these from: https://console.twilio.com
TWILIO_ACCOUNT_SID=your_account_sid_here
TWILIO_AUTH_TOKEN=your_auth_token_here

# WhatsApp Sandbox number (default Twilio sandbox)
TWILIO_FROM_NUMBER=whatsapp:+14155238886

# Server port
PORT=8000
```

> **Never commit your `.env` to version control.** Add it to `.gitignore`.

---

## ▶️ Running the Server

```bash
python run.py
```

You should see:

```
INFO  Warming up ATRA classifier …
INFO  ATRA classifier trained on 25001 records, 30 disease classes.
INFO  Loading Nagaland Doctors dataset …
INFO  DoctorRanker loaded 332 doctors.
INFO  ✅ Startup complete. Ready to serve WhatsApp requests.
INFO  Uvicorn running on http://0.0.0.0:8000
```

> The ML model trains automatically at startup — this takes ~5–10 seconds on first launch.

---

## 📱 Connecting to WhatsApp (Twilio)

### Step 1 — Expose your server publicly with ngrok

```bash
ngrok http 8000
```

Copy the HTTPS URL, e.g.: `https://abc123xyz.ngrok.io`

### Step 2 — Configure Twilio WhatsApp Webhook

1. Log in to [Twilio Console](https://console.twilio.com)
2. If using the **WhatsApp Sandbox**, go to **Messaging → Try it out → Send a WhatsApp message**. If using a **live approved number**, go to **Messaging → Senders → WhatsApp Senders**.
3. Under **Sandbox Settings** (or your sender's webhook settings), set:
   - **"When a message comes in"** → `https://abc123xyz.ngrok.io/webhook`
   - Method: `HTTP POST`
4. Save the settings

### Step 3 — Join the Sandbox (if applicable)

If using the **Sandbox**, join it by sending this message from your WhatsApp to the Twilio sandbox number:

```
join <your-sandbox-keyword>
```

The sandbox keyword is shown in the Twilio Console (e.g. `join dark-river`). If using a **live approved sender**, skip this step.

### Step 4 — Start chatting!

Send any message to the Twilio WhatsApp number and the bot will respond.

---

## 🧪 Testing

Run the full test suite (no Twilio account required):

```bash
python -m pytest tests/ -v
```

### Expected output:
```
tests/test_classifier.py::TestATRAClassifier::test_returns_three_specialties       PASSED
tests/test_classifier.py::TestATRAClassifier::test_pediatrics_boosted_for_child    PASSED
tests/test_classifier.py::TestATRAClassifier::test_pulmonology_for_respiratory_adult PASSED
tests/test_classifier.py::TestATRAClassifier::test_gynae_boosted_for_female_with_abdominal_pain PASSED
tests/test_classifier.py::TestATRAClassifier::test_cardiac_symptoms_adult_male     PASSED
tests/test_classifier.py::TestATRAClassifier::test_all_returned_specialties_are_strings PASSED
tests/test_classifier.py::TestATRAClassifier::test_vague_symptoms_fall_back_to_general PASSED
tests/test_classifier.py::TestATRAClassifier::test_elderly_patient_musculoskeletal PASSED
tests/test_doctor_ranker.py::TestDoctorRanker::test_returns_list                   PASSED
tests/test_doctor_ranker.py::TestDoctorRanker::test_kohima_general_medicine_returns_results PASSED
... (30 more tests)

40 passed in 101s
```

### Test without Twilio (via curl / Postman)

```bash
# Simulate step 1 — symptoms
curl -X POST http://localhost:8000/webhook \
  -d "From=whatsapp:+919000000001&Body=I have fever and headache"

# Simulate step 2 — age
curl -X POST http://localhost:8000/webhook \
  -d "From=whatsapp:+919000000001&Body=29"

# Simulate step 3 — gender
curl -X POST http://localhost:8000/webhook \
  -d "From=whatsapp:+919000000001&Body=Male"

# Simulate step 4 — location
curl -X POST http://localhost:8000/webhook \
  -d "From=whatsapp:+919000000001&Body=Kohima"
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/webhook` | Main Twilio WhatsApp webhook |
| `GET` | `/health` | Health check + active session count |
| `GET` | `/` | API info |
| `GET` | `/docs` | Interactive Swagger UI |

### Health check response:
```json
{
  "status": "ok",
  "active_sessions": 3
}
```

---

## 💬 Sample Conversation

```
👤 User:  "I have severe back pain and shortness of breath"

🤖 Bot:   Thank you for sharing that. 🙏

          To find the most appropriate specialist, could you please
          tell me your age? (Just the number, e.g. 28)

👤 User:  "29"

🤖 Bot:   Got it! One more quick question — what is your gender?
          • Male
          • Female
          • Other

👤 User:  "Male"

🤖 Bot:   Based on what you've shared, the most relevant specialists
          for you are:

          1️⃣ Pulmonology
          2️⃣ General Medicine
          3️⃣ Orthopaedic

          To find the best doctors near you, which district or city
          in Nagaland are you currently located in?

👤 User:  "Kohima"

🤖 Bot:   ✅ Here are the top recommended doctors near Kohima:

          1. Dr. Ramheigum Dipeing
             🩺 Cardiology and General Medicine | 📅 20 yrs experience
             🏥 Dipeing Medical Clinic

          2. Dr. Watsutho Nyuthe
             🩺 General Medicine | 📅 16 yrs experience
             🏥 Naga Hospital Authority (NHAK)

          3. Dr. Vikuto A Wotsa
             🩺 General Medicine | 📅 19 yrs experience
             🏥 Naga Hospital Authority (NHAK)

          Please visit the hospital at your earliest convenience
          for a proper medical evaluation.

          🙏 Take care and get well soon!
```

---

## 🚨 Emergency Protocol

If a user mentions **any** of the following, the bot **immediately** bypasses the triage flow and sends an emergency message:

| Trigger Keywords |
|---|
| chest pain, severe chest |
| difficulty breathing, shortness of breath, can't breathe, not breathing |
| unconscious, fainted, passing out, collapsed |
| heavy bleeding, bleeding heavily |
| heart attack, stroke, seizure |
| paralysis / paralysed |
| suicide, kill myself, overdose |

**Emergency Response:**
```
🚨 EMERGENCY ALERT 🚨

Based on what you've described, this sounds like a medical emergency.
Please take immediate action:

📞 Call Emergency Services: 112 (India National Emergency)
🏥 Go to the nearest Emergency Room immediately.
```

---

## 🛡️ Constraints & Guardrails

| Rule | Detail |
|---|---|
| **No Diagnosing** | Disease names from `Healthcare.csv` are NEVER shown to users |
| **ATRA Compliance** | Always returns exactly 3 specialties |
| **Ambiguity Handling** | Vague symptoms → `General Medicine` as safe fallback |
| **Conversational Tone** | Short, empathetic, jargon-free messages |
| **Location Validation** | Only accepts known Nagaland districts |
| **Session Isolation** | Each WhatsApp number has a completely independent session |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Web Framework | [FastAPI](https://fastapi.tiangolo.com/) |
| ASGI Server | [Uvicorn](https://www.uvicorn.org/) |
| WhatsApp API | [Twilio](https://www.twilio.com/whatsapp) |
| ML — Vectorizer | [TF-IDF (scikit-learn)](https://scikit-learn.org/) |
| ML — Classifier | [Random Forest (scikit-learn)](https://scikit-learn.org/) |
| Data Processing | [Pandas](https://pandas.pydata.org/) |
| Geospatial Math | [SciPy](https://scipy.org/) + Haversine formula |
| Testing | [pytest](https://pytest.org/) + FastAPI TestClient |
| Environment | [python-dotenv](https://pypi.org/project/python-dotenv/) |

---

## 📝 License

This project was developed as a **BCA Final Year Project**. All healthcare data is used for educational and research purposes only.

---

<div align="center">
Made with ❤️ for the people of Nagaland
</div>
