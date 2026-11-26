# Student Course Registration Agent --- End-to-End Implementation Plan

**Project:** Task 2 --- Multi-turn information collection and tool
execution\
**Primary language:** Python\
**Development environment:** VS Code with Codex\
**Workflow framework:** LangGraph\
**Purpose:** Build an agent that collects student details over multiple
messages, validates and updates them, and performs registration only
after validation and explicit confirmation.

------------------------------------------------------------------------

## 1. Source requirements

The project brief requires an agent that collects, validates, and
updates information before executing a registration operation.

### Required tools

  Tool                         Responsibility
  ---------------------------- --------------------------------------
  `get_available_courses`      Retrieve available courses
  `check_course_eligibility`   Validate eligibility
  `register_student`           Register the student in mock storage

### Functional requirements

1.  Extract information using LLM structured output.
2.  Maintain collected fields in custom graph state.
3.  Ask follow-up questions for missing fields.
4.  Allow corrections to previously provided information.
5.  Register only after validation and explicit confirmation.
6.  Invalidate confirmation when relevant information changes.
7.  Maintain conversation state using checkpointing.

### Acceptance scenarios from the brief

  -----------------------------------------------------------------------
  User input / scenario               Expected behaviour
  ----------------------------------- -----------------------------------
  "Show available AI courses"         Retrieve courses

  "Register me for C101"              Ask for missing student information

  "My name is Rahul and my score is   Update state and check eligibility
  80%"                                when sufficient information is
                                      available

  "Actually, my score is 85%"         Update state and revalidate

  "Confirm registration"              Execute registration tool, provided
                                      current details are valid and
                                      confirmation is applicable

  "Register with a score of 150%"     Reject invalid input
  -----------------------------------------------------------------------

**Important:** The brief does not specify every student field, exact
eligibility thresholds, or a full course catalogue. These are
implementation decisions and must be documented as configurable sample
data, not treated as facts from the brief.

------------------------------------------------------------------------

## 2. Implementation principles

-   Build from an empty project folder; do not assume a virtual
    environment or dependencies already exist.
-   Use Codex for one approved phase at a time.
-   Inspect existing files before creating or overwriting them.
-   Keep business rules in Python tools and validation code, not only in
    prompts.
-   Use Pydantic for validated data structures.
-   Use LangGraph for stateful workflow orchestration.
-   Keep registration behind eligibility validation and explicit user
    confirmation.
-   Use a stable conversation `thread_id` for checkpointing.
-   Do not select or hard-code an LLM provider/model until the
    structured-extraction phase.
-   Keep secrets in `.env`; never commit `.env`.
-   Run tests after each phase and fix failures before moving on.

------------------------------------------------------------------------

## 3. Technology choices

  Area                                 Initial choice
  ------------------------------------ ----------------------------------------
  Language                             Python 3.11 or 3.12
  Editor / coding assistant            VS Code + Codex
  Agent workflow                       LangGraph
  LLM integration                      LangChain
  Structured extraction / validation   Pydantic
  API layer                            FastAPI
  Local course data                    JSON
  Initial registration mock storage    JSON
  Automated tests                      Pytest
  Initial checkpointing                In-memory checkpointer for development
  Persistent checkpointing             PostgreSQL, if/when configured

### Model and API configuration

Do not choose the model in Phase 1. At the structured-output phase,
compare the available API endpoint/model configuration against the
required structured-output support, compatibility, and token limits. Put
model configuration behind environment variables and a small
factory/module so it can be changed without rewriting the graph.

------------------------------------------------------------------------

## 4. Data plan

The brief requires course retrieval and registration in mock storage,
but it does not provide a dataset. Use small, synthetic sample data.

### 4.1 Course data --- `data/courses.json`

Suggested fields:

-   `course_id`
-   `course_name`
-   `category`
-   `description`
-   `minimum_score`
-   `available`

Suggested sample courses and thresholds (project configuration choices):

  Course ID   Course                          Minimum score
  ----------- ----------------------------- ---------------
  C101        Artificial Intelligence                    60
  C102        Machine Learning                           65
  C103        Deep Learning                              70
  C104        Natural Language Processing                65
  C105        Generative AI                              70

Make thresholds configurable in the JSON file. The eligibility tool
should read the course's configured threshold rather than hard-code it.

### 4.2 Student details

Collect the fields required by the registration workflow through
conversation. A practical initial schema is:

-   `student_name`
-   `student_id`
-   `course_id`
-   `score`

Confirm these fields and any additional organizational requirements
before finalizing the schema. Student information should be held in
graph state during the conversation; it does not require a pre-existing
Excel dataset.

### 4.3 Registration data --- `data/registrations.json`

Initialize this as an empty JSON array:

``` json
[]
```

The registration tool appends a successful registration record. Use safe
file handling and prevent duplicate registrations according to a
documented rule, such as the same student registering for the same
course twice.

### 4.4 Encoding

Write JSON files as UTF-8 **without BOM**. In Python, use
`encoding="utf-8"` consistently. Validate both files by loading them
with `json.load`.

------------------------------------------------------------------------

## 5. End-to-end architecture

``` text
Student / Client
      |
      v
FastAPI chat endpoint
      |
      v
LangGraph workflow
      |
      +--> Read latest user message
      |
      +--> Extract structured fields (LLM + Pydantic)
      |
      +--> Update graph state / apply corrections
      |
      +--> Check required fields
      |       |
      |       +--> Missing fields: ask follow-up and wait
      |       |
      |       +--> Complete: validate field values
      |
      +--> Retrieve course / check eligibility
      |
      +--> Ask for explicit confirmation
      |
      +--> Verify confirmation matches current details
      |
      +--> Register student tool
      |
      v
Mock registration storage (JSON)

LangGraph checkpointer stores conversation state by thread_id.
```

The LLM should not be allowed to bypass the workflow and directly write
registration records. The graph controls when the registration tool can
run.

------------------------------------------------------------------------

## 6. Proposed project structure

Create this structure progressively. Do not create every file in one
large Codex operation.

``` text
registration_operation/
|
+-- app/
|   +-- __init__.py
|   +-- main.py
|   |
|   +-- agent/
|   |   +-- __init__.py
|   |   +-- graph.py
|   |   +-- state.py
|   |   +-- nodes.py
|   |   +-- prompts.py
|   |   +-- routing.py
|   |
|   +-- tools/
|   |   +-- __init__.py
|   |   +-- course_tools.py
|   |   +-- eligibility_tools.py
|   |   +-- registration_tools.py
|   |
|   +-- schemas/
|   |   +-- __init__.py
|   |   +-- student.py
|   |   +-- tool_results.py
|   |
|   +-- storage/
|   |   +-- __init__.py
|   |   +-- json_storage.py
|   |   +-- checkpointer.py
|   |
|   +-- api/
|       +-- __init__.py
|       +-- routes.py
|
+-- data/
|   +-- courses.json
|   +-- registrations.json
|
+-- tests/
|   +-- test_course_tools.py
|   +-- test_eligibility_tools.py
|   +-- test_registration_tools.py
|   +-- test_extraction.py
|   +-- test_workflow.py
|   +-- test_checkpointing.py
|   +-- test_api.py
|
+-- .env.example
+-- .gitignore
+-- requirements.txt
+-- README.md
```

------------------------------------------------------------------------

# 7. Phased implementation --- from an empty folder

## Phase 0 --- Confirm the workspace

**Goal:** Make sure VS Code is opened at the intended project root.

Tasks:

1.  Open the `registration_operation` folder in VS Code.
2.  Open the integrated PowerShell terminal.
3.  Confirm the current directory with `pwd`.
4.  Confirm Python is available with `python --version`.
5.  Confirm pip is available with `python -m pip --version`.

Suggested Python version: 3.11 or 3.12.

**Exit criteria:** Terminal is at the project root and Python/pip work.

## Phase 1 --- Create the virtual environment and project foundation

**Goal:** Establish a clean, reproducible Python project before writing
application code.

### Windows PowerShell commands

Run from the project root:

``` powershell
python -m venv .venv
```

Activate it:

``` powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use this for the current terminal
session only:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Verify that the prompt shows `(.venv)` and run:

``` powershell
python --version
python -m pip --version
```

Upgrade pip:

``` powershell
python -m pip install --upgrade pip
```

Create the initial folders:

``` powershell
New-Item -ItemType Directory -Force app, app\agent, app\tools, app\schemas, app\storage, app\api, data, tests
```

Create the initial files:

``` powershell
New-Item -ItemType File -Force requirements.txt, .env.example, .gitignore, README.md
```

Add `__init__.py` files to the Python packages:

``` powershell
New-Item -ItemType File -Force app\__init__.py, app\agent\__init__.py, app\tools\__init__.py, app\schemas\__init__.py, app\storage\__init__.py, app\api\__init__.py
```

### Initial `.gitignore`

``` gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.env
.vscode/
.idea/
*.log
```

Keep `.env.example` in source control, but never put real API keys in
it.

### Initial dependency strategy

Do not guess and install every possible package at once. Add only the
dependencies needed for the upcoming phases, then record working
versions in `requirements.txt`.

Expected package groups:

-   Core: `langgraph`, `langchain`, `pydantic`, `python-dotenv`
-   Model integration: the provider integration package selected later
-   API: `fastapi`, `uvicorn`
-   Tests: `pytest`, `httpx`
-   PostgreSQL checkpointing: add the relevant LangGraph PostgreSQL
    checkpoint package and PostgreSQL driver only when PostgreSQL
    persistence is introduced.

At the start of Phase 1, the environment can remain minimal. A first
dependency installation can be done after the project confirms the
package set for Phase 2/3.

**Exit criteria:**

-   `.venv` exists and activates.
-   Python and pip run from the virtual environment.
-   Initial folders and project files exist.
-   `.gitignore` excludes `.venv` and `.env`.

## Phase 2 --- Create and verify sample JSON data

**Goal:** Prepare the course catalogue and empty registration storage.

Create:

-   `data/courses.json` with the five proposed synthetic course records.
-   `data/registrations.json` containing `[]`.

Requirements:

1.  Valid JSON syntax.
2.  Consistent field names and types.
3.  Course thresholds stored in the data, not hard-coded in tool logic.
4.  UTF-8 encoding without BOM.
5.  No real student personal data.

Verify from the project root:

``` powershell
python -c "import json; [json.load(open(f'data/{f}', encoding='utf-8')) for f in ['courses.json', 'registrations.json']]; print('Both JSON files are valid!')"
```

**Exit criteria:** Both files exist and load successfully using standard
UTF-8.

## Phase 3 --- Implement the three tools independently

**Goal:** Build and test business operations before connecting an LLM or
LangGraph.

### Tool 1: `get_available_courses`

Responsibilities:

-   Read `courses.json`.
-   Return available courses.
-   Handle missing or malformed files clearly.
-   Return structured Python data, not a manually formatted string as
    the only result.

### Tool 2: `check_course_eligibility`

Responsibilities:

-   Accept a course ID and student score.
-   Confirm the course exists and is available.
-   Validate score boundaries (0--100 inclusive, if percentage is the
    agreed score format).
-   Read the minimum score from the course record.
-   Return an explicit eligible/ineligible result and reason.

### Tool 3: `register_student`

Responsibilities:

-   Accept validated student and course details.
-   Be called only after the graph's validation and confirmation gates.
-   Append a registration record to `registrations.json`.
-   Generate a registration ID.
-   Handle malformed storage and write errors.
-   Prevent duplicate registration according to the agreed rule.

Use atomic or otherwise safe file updates where practical. Do not let
the LLM write directly to the JSON file.

### Tests

Write pytest tests for:

-   Available and unavailable courses.
-   Unknown course IDs.
-   Scores below, at, and above the configured threshold.
-   Scores below 0 and above 100.
-   Successful registration.
-   Duplicate registration.
-   Missing or invalid storage files.

**Exit criteria:** All three tools work without LangGraph and their
tests pass.

## Phase 4 --- Define Pydantic schemas and LangGraph state

**Goal:** Establish reliable data contracts.

Create Pydantic models for:

-   Extracted student fields.
-   Student registration details.
-   Eligibility result.
-   Registration result.

Use optional fields for information that may not have been supplied yet.
Validate score boundaries. Decide how the extractor represents "not
mentioned" versus "explicitly corrected".

Define a typed LangGraph state. It will likely contain:

-   Conversation messages.
-   Student name.
-   Student ID.
-   Course ID.
-   Score.
-   Missing fields.
-   Eligibility result.
-   Validation errors.
-   Confirmation status or confirmation fingerprint.
-   Registration status and result.

Use reducers or state update logic appropriately so new messages are
appended and collected fields are updated without accidentally erasing
earlier values.

**Exit criteria:** Pydantic validation and state update tests pass.

## Phase 5 --- Select model and implement structured extraction

**Goal:** Extract fields from natural-language messages.

Only at this phase, decide which available model/API configuration to
use.

Tasks:

1.  Check provider compatibility with the selected LangChain
    integration.
2.  Check structured-output support.
3.  Keep endpoint, model name and API key in environment variables.
4.  Build a small model factory or isolated LLM configuration module.
5.  Create an extraction prompt with clear rules.
6.  Extract only fields stated or clearly corrected by the user.
7.  Do not invent missing student details.
8.  Validate extracted data with Pydantic.
9.  Test partial, complete, ambiguous, corrected and invalid messages.

**Exit criteria:** Example messages reliably produce validated
structured fields, with missing fields left unset.

## Phase 6 --- Build multi-turn collection workflow

**Goal:** Collect all required information across multiple messages.

Implement graph nodes for:

-   Receive/process user input.
-   Extract structured fields.
-   Update state.
-   Identify missing fields.
-   Ask a focused follow-up question.
-   Route to validation when complete.

The agent should ask only for the missing information. It must retain
fields from previous messages.

Test different message orders, such as:

-   Name first, then score, then student ID.
-   Course first, then name and ID.
-   Several fields in one message.
-   A message that supplies no usable field.

**Exit criteria:** Multi-turn collection works without losing previously
supplied fields.

## Phase 7 --- Add correction handling and validation

**Goal:** Allow corrections while keeping the workflow safe.

Tasks:

1.  Detect when a user changes a previously collected value.
2.  Update the corresponding state field.
3.  Recompute missing fields and validation.
4.  Clear eligibility results when relevant details change.
5.  Clear any prior confirmation when details covered by that
    confirmation change.
6.  Re-run eligibility validation against the current course data.
7.  Reject invalid values, including a score of 150%.

A robust approach is to associate confirmation with a
fingerprint/version of the exact details validated. Before registration,
compare the current details with the confirmed details. If they differ,
request validation and confirmation again.

**Exit criteria:** A correction such as 80% to 85% updates state and
causes revalidation. Old confirmation cannot authorize registration of
changed details.

## Phase 8 --- Add explicit confirmation and registration routing

**Goal:** Execute registration only after all gates pass.

The graph must verify:

1.  Required fields are present.
2.  Field validation succeeds.
3.  The course exists and is available.
4.  Eligibility succeeds.
5.  The user explicitly confirms the current details.
6.  The confirmation still matches the details being registered.
7.  Registration has not already been completed.

Only then call `register_student`.

A vague response must not be treated as confirmation. If the user
declines, do not register. If the user changes details, invalidate
confirmation and revalidate.

**Exit criteria:** No test path can register an ineligible, invalid,
incomplete, unconfirmed, or stale-confirmation request.

## Phase 9 --- Add LangGraph checkpointing

**Goal:** Preserve conversations across requests and resume them.

Tasks:

1.  Configure a development checkpointer.
2.  Assign a stable `thread_id` to each conversation.
3.  Pass the same thread ID on subsequent messages in that conversation.
4.  Verify that state is restored on the next invocation.
5.  Test two different thread IDs to ensure conversations remain
    isolated.
6.  Add PostgreSQL checkpointing if persistent storage is required for
    the final deployment.

Do not confuse checkpointing with registration storage: the checkpointer
saves workflow state; `registrations.json` stores successful mock
registrations.

**Exit criteria:** A conversation resumes with its previous fields and
status when the same thread ID is reused.

## Phase 10 --- Integrate FastAPI

**Goal:** Expose the agent through an API.

Implement:

-   FastAPI application entry point.
-   A chat request schema with `thread_id` and `message`.
-   A chat response schema.
-   A route that invokes the compiled LangGraph workflow.
-   Error handling and input validation.
-   A health endpoint if useful.

Test through Swagger UI at `/docs`.

**Exit criteria:** Multiple API requests with the same thread ID
continue the same conversation.

## Phase 11 --- End-to-end testing and documentation

Test every acceptance scenario from the source brief:

-   Show available AI courses.
-   Start registration for C101 with missing details.
-   Supply name and score.
-   Ask for remaining missing information.
-   Correct score from 80% to 85%.
-   Revalidate after correction.
-   Confirm registration.
-   Reject score of 150%.
-   Ensure registration cannot happen before confirmation.
-   Ensure changed details invalidate confirmation.
-   Resume a conversation using checkpointing.

Also test tool errors, unknown courses, duplicate registrations, and
separate conversation threads.

Update `README.md` with:

-   Project objective.
-   Architecture.
-   Python setup instructions.
-   Dependency installation.
-   Environment variable setup.
-   How to run the application.
-   How to run tests.
-   Example conversation/API requests.

**Definition of done:** All source acceptance scenarios pass, tools are
independently tested, multi-turn state works, corrections invalidate
stale confirmation, registration is gated, and conversations can resume
through checkpointing.

------------------------------------------------------------------------

# 8. Codex working method

Use Codex in VS Code as an implementation assistant, but keep the work
phase-based.

For each phase:

1.  Give Codex the prompt for that phase only.
2.  Ask it to inspect the existing project before editing.
3.  Ask for a short implementation plan before file changes.
4.  Approve the plan.
5.  Let Codex implement only the approved scope.
6.  Review the files it changed.
7.  Run the commands and tests in the VS Code terminal.
8.  Share the summary and test output for review before moving forward.

### Reusable Codex instruction

``` text
We are implementing the Student Course Registration Agent
from the project brief and IMPLEMENTATION_PLAN.md.

Work only on the current phase that I explicitly request.

Before editing:
1. Inspect the existing files and folder structure.
2. Read IMPLEMENTATION_PLAN.md.
3. Identify the exact files to create or modify.
4. Explain the implementation plan and wait for approval.

During implementation:
1. Follow the approved requirements and architecture.
2. Use Python type hints and clear function names.
3. Keep business rules outside LLM prompts.
4. Add tests for the current phase.
5. Do not implement future phases.
6. Do not overwrite existing work without explaining why.

After implementation:
1. List files created or modified.
2. Explain important decisions.
3. Give exact terminal commands to run.
4. Report test results and known limitations.

Do not silently change requirements or choose a different
LLM provider/model without discussing it first.
```

------------------------------------------------------------------------

# 9. Progress tracker

Use this checklist to track completion. Mark a phase complete only after
its exit criteria and tests pass.

-   [ ] Phase 0 --- Confirm workspace and Python
-   [ ] Phase 1 --- Virtual environment and project foundation
-   [ ] Phase 2 --- JSON sample data
-   [ ] Phase 3 --- Three independent tools
-   [ ] Phase 4 --- Pydantic schemas and graph state
-   [ ] Phase 5 --- Model selection and structured extraction
-   [ ] Phase 6 --- Multi-turn information collection
-   [ ] Phase 7 --- Corrections and revalidation
-   [ ] Phase 8 --- Confirmation and registration
-   [ ] Phase 9 --- LangGraph checkpointing
-   [ ] Phase 10 --- FastAPI integration
-   [ ] Phase 11 --- End-to-end testing and documentation

------------------------------------------------------------------------

## 10. First action

Start at **Phase 0**, not at tool development.

Open the project root in VS Code and verify Python:

``` powershell
pwd
python --version
python -m pip --version
```

Then complete Phase 1 by creating and activating `.venv`.

Do not ask Codex to build the agent yet. First establish the Python
environment and project foundation. After that, create and validate the
JSON data, then implement and test the three tools.

**Development rule:** Complete one phase, run its checks, share the
results, and only then proceed to the next phase.
