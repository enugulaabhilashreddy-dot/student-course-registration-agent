# Student Course Registration Agent

A conversational assistant that answers course questions, checks eligibility, collects student details, and registers a student only after explicit confirmation. Course thresholds and mock registration records are stored as JSON.

## Architecture

- **FastAPI** exposes the HTTP API and interactive Swagger documentation.
- **LangGraph** manages conversation state, follow-up questions, corrections, eligibility revalidation, and confirmation.
- **Pydantic** validates student information and API/tool results.
- **LangChain** connects the configured chat model to structured extraction.
- **JSON tools** read `data/courses.json` and write successful registrations to `data/registrations.json` using atomic writes and file locking.
- **Tests** use fake model extraction and temporary JSON files so they do not call a live model or write to the project registration data.

The intent layer can handle more than one request in a message. Course listings and counts, catalogue details, minimum score requirements, availability, and comparisons are answered from the current JSON catalogue. Personal eligibility checks call the eligibility tool and ask for missing course or score information without opening registration. Stored registration status is checked only when the user provides the needed student and course IDs. Natural-language aliases are configured per course in the optional `aliases` field in `data/courses.json`; ambiguous aliases lead to a clarification.

The request flow is:

```text
POST /chat -> FastAPI schema validation -> invoke_turn(thread_id) -> intent classification
                                                             |               |
                                        course/eligibility/status inquiry   registration
                                                             |               |
                                            JSON tools for factual answers  collect -> validate
                                                                             -> explicit confirm
                                                                             -> JSON registration
```

## Prerequisites

- Python 3.11 or 3.12
- PowerShell on Windows (commands below use PowerShell)
- Access to the OpenAI-compatible model endpoint configured in `.env`

## Setup

Run these commands from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, allow it for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Environment configuration

Copy the example file and replace the placeholder API key with the key for your configured endpoint:

```powershell
Copy-Item .env.example .env
```

The settings are:

| Variable | Purpose |
| --- | --- |
| `OPENAI_BASE_URL` | OpenAI-compatible API base URL |
| `OPENAI_MODEL` | Model name exposed by that endpoint |
| `OPENAI_API_KEY` | Endpoint credential; keep this value in `.env` |
| `OPENAI_STRUCTURED_OUTPUT_METHOD` | Structured extraction mode (`json_schema`, `function_calling`, or `json_mode`) |

Do not commit `.env` or put credentials in source code. `.env.example` contains a placeholder only.

## Run the API

```powershell
uvicorn app.main:app --reload
```

Swagger UI is available at <http://127.0.0.1:8000/docs>. The application creates one graph and in-memory checkpointer per process. Keep the same `thread_id` for every request in a conversation. A reload, server restart, or different worker process will not have that in-memory conversation.

## Run the Streamlit chat interface

Install the updated dependencies after adding the UI:

```powershell
python -m pip install -r requirements.txt
```

Start FastAPI in one terminal from the project root:

```powershell
uvicorn app.main:app --reload
```

Start Streamlit in a second terminal:

```powershell
streamlit run app/streamlit_app.py
```

The chat opens at <http://localhost:8501>. The UI sends requests to `FASTAPI_BASE_URL`, which defaults to `http://127.0.0.1:8000`. Set this variable in `.env` if FastAPI is running at another address. The sidebar keeps recent conversation IDs for the current Streamlit browser session; choose **New chat** to create a separate thread. Conversations remain available only while the FastAPI process and its `InMemorySaver` are running.

## API endpoints

### `GET /health`

Checks that the API has initialized its graph:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### `GET /courses`

Lists courses marked available in `data/courses.json`:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/courses
```

### `POST /chat`

Send a message with a stable thread ID. Reuse that ID on subsequent turns. The chat can answer one or several course questions, check personal eligibility when given a course and score, look up an existing registration when given both IDs, or start a new registration. A question about a course's minimum score reports the catalogue requirement; it does not evaluate the student's personal score. If the intent or course reference is unclear, it asks a focused question:

```powershell
$body = @{ thread_id = 'demo-1'; message = 'I want to register for C101' } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/chat -Method Post -ContentType 'application/json' -Body $body
```

Continue by sending collected details with `thread_id = 'demo-1'`. The agent will request missing details and check eligibility. It will register only after an explicit confirmation such as `CONFIRM REGISTRATION`.

Course names, descriptions, availability, and thresholds come from `data/courses.json`. Eligibility decisions use the configured threshold through the eligibility tool. A registration status inquiry checks only whether a matching student ID/course ID pair is present in `registrations.json`; it cannot report pending or declined requests.

Examples of supported course questions include “List available courses”, “How many courses are there?”, “What is the minimum score for NLP?”, “Is C103 available?”, and “Compare C101 and C105”. These are answered from the catalogue and do not collect registration details. Explicit requests such as “Am I eligible for C101 with 80%?” use the eligibility tool. Abbreviations such as AI, ML, DL, NLP, and GenAI are aliases in the course JSON and can be changed there.

### `GET /conversation/{thread_id}`

Read the messages and current registration state for a conversation:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/conversation/demo-1
```

## Run tests

```powershell
python -m pytest -q
python -m pip check
```

Tests use temporary course/registration files or injected fake registration functions. Extraction tests use deterministic fake models; the automated suite does not call the configured model endpoint or modify `data/registrations.json`.

## Data files

- `data/courses.json` is the course catalogue. `minimum_score` defines each course's eligibility threshold, and `available` controls whether it can be selected.
- `data/registrations.json` is the mock registration store. A successful registration appends a record with a generated registration ID.

The registration tool uses file locking and atomic replacement, but JSON storage is intended for this project's mock/local use rather than a multi-host production database.

## Current limitations

- **Checkpoint lifetime:** `InMemorySaver` stores conversation state only in the running process. Restarting or reloading the server discards conversations; multiple workers do not share them. PostgreSQL checkpointing is not configured.
- **Registration persistence:** registrations are stored in a local JSON file, not PostgreSQL or another shared database.
- **Access control:** the API has no authentication. Conversation responses contain student information, so expose it only in a trusted development environment.
- **Model availability:** chat requests that need extraction require the configured endpoint and credentials to be available. Automated tests mock extraction and do not validate live provider connectivity.
