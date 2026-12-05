# Universal AI Development Framework: GSD + Ralph Loop + Ponytail + Autonomous Subagents + Adversarial Testing

> **Mandatory Global Workflow for All Projects (New & Existing)**
> Follow the Unified 5-Pillar Development Lifecycle for every task and codebase.

---

## The Unified Development Lifecycle

```
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  01. PLAN (GSD)  │ ─► │ 02. BUILD (Ralph)│ ─► │03. LEAN (Ponytail│ ─► │ 04. SUBAGENTS   │ ─► │ 05. ADVERSARIAL  │
│ Upfront Division │    │ Multi-Agent Wave │    │ Zero-bloat audit │    │ Turn-1 Fan-Out   │    │ Hostile QA &     │
│ State on disk    │    │ Empirical log    │    │ Ladder of change │    │ Concurrent Exec  │    │ Zero-hardcoding  │
└──────────────────┘    └──────────────────┘    └──────────────────┘    └──────────────────┘    └──────────────────┘
```

---

## 1. PHASE 1: PLAN (Get Shit Done — GSD)
- **Upfront Task Decomposition**: Before writing any implementation code, decompose any non-trivial task into 2 to 4 independent, concurrent work packages with strict file/module boundaries.
- **State Externalization**: Keep memory on disk (`.gsd/STATE.md`, `.gsd/ROADMAP.md`, `.gsd/SPEC.md`).
- **Atomic Tasks**: Every task must define:
  1. Target files (strictly non-overlapping for parallel execution)
  2. Concrete action
  3. `<verify>` command/test
  4. Done criterion
- **Proper GSD Tool & Repo Utilization**: Leverage GSD structures (`.gsd/STATE.md`, `.gsd/ROADMAP.md`, `.gsd/phases/`) and GSD subagents (`gsd-researcher`, `gsd-planner`, `gsd-executor`, `gsd-verifier`, `gsd-debugger`).
- **Planning Lock**: No implementation code in the orchestrator context until subagent work packages are clear.

---

## 2. PHASE 2: BUILD & VERIFY (Ralph Loop & High-Throughput Concurrency)
- **Zero-Wait Parallel Dispatch**: When executing tasks or waves, all independent subagents MUST be launched simultaneously in the SAME turn.
- **Worker-Level Atomic Focus**: Each worker subagent has ONE atomic domain/plan so its context stays 100% clean and free of hallucinations.
- **Orchestrator Role (Wave Synthesizer)**: The orchestrator is purely a parallel dispatcher and wave synthesizer. It NEVER executes independent tasks serially one-by-one.
- **Wave-Based Progression**: Advance to the next wave only after the current wave passes empirical verification. Within a wave, all independent subagents execute simultaneously in the background.
- **Empirical Proof**: Every completed task must provide captured evidence (test runner output, build artifact, exit code 0) before closing.
- **Append-Only Progress**: Log completed tasks, timestamps, and verification proof to `progress.txt`. Never erase history.
- **State Persistence**: Update checkboxes in `PRD.md` upon completion (`- [x] Task N`).
- **Atomic Commits**: Create an atomic git commit per task (`feat: ...` / `fix: ...`).

---

## 3. PHASE 3: LEAN EXECUTION & CODE REVIEW (Ponytail)
- **Lazy Senior Dev Philosophy**: "He says nothing. He writes one line. It works." The best code is the code never written. Solve the whole problem with the least new code.
- **The Smallest Complete Change Ladder**:
  1. *Does it need to exist?* Skip unrequested features, options, and speculative abstractions.
  2. *Already in codebase?* Reuse existing helpers, components, services, and patterns.
  3. *Standard library / platform feature?* Use native platform capabilities before third-party code.
  4. *Installed dependency?* Never add a new dependency for what takes a few clean lines.
  5. *One-liner?* If a reader understands it at a glance, write one line.
  6. *Otherwise*: The absolute minimum code that works.
- **Never Cut**: Trust-boundary validation, data-loss error handling, security, hardware calibration.
- **Non-trivial Logic Check**: Every non-trivial logic block (branch, loop, parser, security) must leave one small test or self-check.
- **100% Offline Review**: Run `/ponytail-review` on any change and `/ponytail-audit` on the repository without requiring any external accounts, cloud tokens, or API keys.

---

## 4. PHASE 4: MANDATORY UPFRONT SUBAGENT DECOMPOSITION & TRUE PARALLEL CONCURRENCY

> **THE GOLDEN ZERO-PROMPTING PARALLEL RULE:**
> 1. The user must NEVER have to ask to divide work into subagents or remind the agent to run them in parallel.
> 2. UPON RECEIVING ANY TASK (>1 layer, >2 files, or >50 lines of code), the orchestrator MUST IMMEDIATELY:
>    - **Divide the task upfront** into 2 to 4 independent subagent work packages.
>    - **Dispatch ALL independent subagents simultaneously in the EXACT SAME TURN** (Turn 1 Fan-Out).
>    - **STRICTLY FORBIDDEN:** Executing one subagent, waiting for it, and then executing the next one in serial waterfall!

### 4.1 Upfront Subagent Decomposition Archetypes
When dividing a task upfront, map to specialized GSD subagents:
1. **Core / Backend / Data Layer**: `gsd-executor` (DB migrations, API routes, domain logic, service layer)
2. **UI / Frontend / Client Layer**: `gsd-executor` (Screens, components, client state, styling)
3. **Adversarial QA / Security / Test Suite**: `gsd-verifier` or `gsd-executor` (Independent black-box tests, chaos testing, security boundaries)
4. **Research / Mapping (when required)**: `gsd-researcher` (Exploration, dependency mapping, file discovery)

### 4.2 Simultaneous Turn-1 Fan-Out Protocol
- **Parallel Dispatch**: In the first turn of execution, emit multiple `invoke_subagent` tool calls in the SAME turn:
  ```json
  invoke_subagent(TypeName="gsd-executor", Role="Backend API Implementer", Workspace="inherit", ...)
  invoke_subagent(TypeName="gsd-executor", Role="Frontend UI Implementer", Workspace="inherit", ...)
  invoke_subagent(TypeName="gsd-verifier", Role="Adversarial QA Tester", Workspace="inherit", ...)
  ```
- **Workspace Isolation for Concurrency**:
  - `inherit`: Used when subagents modify non-overlapping files/directories (e.g. `backend/` vs `frontend/` vs `tests/`).
  - `branch`: Required when subagents modify overlapping codebase trees, creating isolated git worktrees merged cleanly upon wave completion.
  - `share`: Used for read-only research, exploration, or verifier audits.
- **Reactive Synchronization (Fan-In)**:
  - Antigravity automatically resumes the orchestrator when background subagents complete. **NEVER poll in a loop.**
  - Orchestrator waits reactively for all subagents in the wave to complete.
  - When all parallel subagents return proof, orchestrator merges outputs, verifies integration, and updates `PRD.md` and `progress.txt`.

### 4.3 Strict Anti-Hallucination & Context Boundary Rules
- **Executive Supervisor Context**: The main orchestrator context NEVER reads entire source files or accumulates raw terminal output. High-level state stays in `.gsd/STATE.md`.
- **Explicit Fact Injection**: Subagents inherit no dirty history. Orchestrator passes exact file paths, explicit requirements, constraints, and verification commands in each subagent prompt.
- **Empirical Grounding (Zero Assumption)**: No subagent is marked "Done" without captured proof (exit code 0, test runner output, curl response, build artifact).
- **Fresh Context Reset (3-Strike Rule)**: If an implementation or debugging attempt fails twice, stop immediately. Dump state to disk and spawn a clean `gsd-debugger` subagent with the exact failure log.

---

## 5. PHASE 5: REAL-USER ADVERSARIAL TESTING & ZERO-COMPROMISE IMPLEMENTATION

> **STRICT BAN ON HARDCODED LOGIC & TAUTOLOGICAL TESTS**
> Code must be genuine and generic. Tests must actively try to BREAK the implementation from a hostile, real-world user perspective.

### 5.1 Strict Anti-Hardcoding & Zero-Fake-Fallback Rules
1. **No Mock Bypasses or Hardcoded Stubs**: Never return hardcoded constants, mock IDs, static strings, or fake success responses where dynamic database queries, real calculations, or business logic are required.
2. **No Silent Error Swallowing**: Strictly forbid empty `try/catch` or `except: pass` blocks that mask failures. Errors at trust boundaries must be explicitly handled, logged, and surfaced.
3. **No Brittle Fallbacks**: Do not insert fallback mechanisms that silently downgrade security or bypass validations when something fails. Fail closed and loudly.

### 5.2 Adversarial Real-User Test Generation (Black-Box Verification)
1. **Decoupled Test Authoring**: Tests must NEVER be written to mirror the implementation shortcuts ("tautological tests"). Tests MUST be constructed independently from the requirements/specification, simulating an actual human user interacting with the system.
2. **Hostile & Skeptical User Scenarios**:
   - **Boundary & Extreme Inputs**: Null, empty string, negative numbers, extreme scale, Unicode, malformed JSON, SQL/script injection payloads.
   - **Chaos & Concurrency**: Rapid duplicate submissions, out-of-order state transitions (e.g., checkout before cart creation), race conditions, and network interruptions.
   - **Contract & Schema Violations**: Testing how the system responds when an external client sends unexpected extra fields or omitted required fields.
3. **Red-Green-Refactor Obligation**:
   - If an adversarial test fails, the agent MUST fix the **production codebase** to handle the real-world condition gracefully.
   - **The agent is strictly prohibited from dumbing down or weakening the test to make it pass.** The code must adapt to the test, never the test to the buggy code.

---

## 6. Automatic Workspace Bootstrap
- If a workspace lacks the setup, it can be initialized in seconds by running:
  ```powershell
  init-project
  ```
- The agent should automatically maintain `.gsd/`, `PRD.md`, and `progress.txt` in any project.
