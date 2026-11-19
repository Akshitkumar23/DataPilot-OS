# DataPilot Autonomous Data Scientist — Verified Master Plan

**Status:** Research and planning complete; implementation not started by this document  
**Planning date:** 2026-11-19  
**North star:** A single Home Copilot where the user can describe a data-science or desktop task, select or type a local path, review a truthful plan, and let DataPilot perform authorized work with evidence, checkpoints, approvals, and recovery.

## 1. Executive decision

The product is feasible, but it must not be built as an unrestricted chatbot with a PowerShell escape hatch. “Codex-like” means a capable reasoning loop over registered tools, bounded filesystem/process access, explicit grants, durable task state, observable execution, and confirmation at consequential boundaries.

DataPilot is currently at the **integration phase**, not at the “invent every data-science engine” phase. The repository already contains:

- Home Copilot Plan/Act UX and an exact persisted-plan execution contract;
- local file/folder pickers and source-native dataset connection;
- a typed workspace-agent tool registry, path-containment checks, approvals, evidence, rollback concepts, and dataset analysis;
- deterministic EDA, SQL, ML, time-series, streaming, governance, receipts, and reporting components.

The primary gap is that these capabilities are disconnected. The first implementation must create one durable task/investigation spine and route Home Copilot through it. Adding more studios or fine-tuning first would increase fragmentation without solving autonomy.

## 2. Product contract

### 2.1 One surface, two modes

Keep the current Home Copilot composition. The compact mode switch remains next to the composer.

- **Plan:** may inspect authorized paths, discover files, profile schemas, ask semantic questions, propose steps, costs, risks, outputs, approvals, and verification. It must not mutate user data, execute effectful commands, or imply completion.
- **Act:** executes only an approved, persisted plan version. Any change in goal, source fingerprint, plan version, normalized arguments, or permission invalidates the approval and returns to review.

Both modes may have access to the complete tool catalog at the policy layer. “Full access” does not mean every tool is automatically executable: Plan is read-only by contract, and Act is constrained by grants and risk-specific confirmation.

### 2.2 Local paths without upload

Desktop behavior:

1. User clicks Open File/Open Folder or provides a path.
2. Native Electron dialog or validated text input returns the absolute source path.
3. DataPilot records a scoped capability grant for that file/directory.
4. Engines read from the original location; no hidden copy/upload is made.
5. Outputs default to a user-approved workspace/output directory.
6. Every source is fingerprinted and provenance is stored.

Upload remains only as an explicit browser/remote-client fallback. The current automatic desktop upload fallback is removed after source-grant parity tests pass.

### 2.3 Meaning of “anything on my laptop”

The safe product promise is: **any task expressible through installed, registered, policy-controlled tools within user-granted scope**. Capability classes:

| Capability | Default | Confirmation rule |
|---|---|---|
| Read selected source/workspace | Allowed after grant | Ask when expanding scope |
| Create/modify in workspace | Act only | Plan approval; show diff/receipt |
| Delete/move/overwrite | Denied by default | Per-operation confirmation and recoverable backup |
| Run commands | Denied by default | Explicit command approval until a real OS sandbox exists |
| Control desktop applications | Future broker | Target window + action preview + observe-after-action |
| Network/external communication | Off by default | Destination-specific grant; always confirm send/publish |
| Credentials/security/system settings | Denied | Narrow, explicit one-time confirmation; fail closed |

## 3. Generic data-scientist operating loop

The reference workflow is translated into a reusable state machine, not hardcoded business logic or a rigid wizard:

1. **Decision contract:** objective, stakeholder decision, success criteria, constraints, deadline, permitted actions.
2. **Authorization and discovery:** granted paths/systems, file inventory, source ownership, freshness.
3. **Physical and semantic schema:** types, keys, units, timestamps, entity meaning, joins, ambiguous fields.
4. **Profiling and measurement audit:** distributions, missingness, duplicates, drift, suspicious values, collection bias.
5. **Data contract / quality gate:** required columns, ranges, uniqueness, referential integrity, acceptance/blocker rules.
6. **Reversible preparation:** cleaning, integration, reconciliation, transformations, lineage, before/after evidence.
7. **Entity/journey reconstruction:** correct grain, event sequence, cohort/window construction, leakage-safe cutoff.
8. **Metric contract:** exact formula, denominator, unit, time window, exclusions, uncertainty, business interpretation.
9. **Descriptive baseline:** segment/cohort comparisons, uncertainty, anomalies, effect sizes.
10. **Statistical/root-cause work:** hypotheses, assumptions, multiplicity, robustness and sensitivity checks.
11. **ML gate:** use prediction only when the decision benefits; choose split strategy, baseline, leakage controls, calibration, error analysis, interpretability.
12. **Experiment/causal gate:** estimand, assignment/identification, power, guardrails, validity threats; prohibit unsupported causal claims.
13. **Decision package:** findings, evidence, limitations, recommended action, alternatives, generated artifacts.
14. **Reproduction and monitoring:** environment, source/code/model fingerprints, acceptance, deployment/monitoring, drift and rollback.

Transitions may move backward. A failed join returns to schema/semantic mapping; leakage returns to journey construction; an undefined denominator returns to the metric contract. Steps 11 and 12 are optional gates, not mandatory decoration.

## 4. Reasoning versus deterministic execution

### LLM responsibilities

- interpret the user goal and identify missing decision context;
- propose typed plans and select relevant tools;
- map semantic concepts to candidate columns with confidence and evidence;
- generate hypotheses, alternative explanations, and verification strategy;
- explain results, uncertainty, limitations, and next choices;
- revise the plan when deterministic evidence invalidates an assumption.

### Code/tool responsibilities

- authorization, path normalization, sandbox policy, approval binding;
- data loading, SQL, statistics, feature construction, model fitting/evaluation;
- schema validation, leakage checks, data-quality rules, fingerprints;
- file mutation, command execution, receipts, checkpoints, rollback;
- determining whether a step actually succeeded.

All LLM outputs crossing into execution use strict schemas and deterministic validators. The model never supplies the final authorization decision, fabricates computed values, or marks its own work verified.

## 5. Target architecture

```text
Home Copilot
  -> Goal / InvestigationSpec
  -> Plan | Act policy router
  -> LLM planner (strict structured output)
  -> deterministic plan validator
  -> durable InvestigationStore (SQLite)
  -> permission broker + scoped grants + approvals
  -> provider registry / typed tools
       DataSourceProvider
       WorkspaceProvider
       ProcessProvider
       DesktopProvider (later)
       Connector/WebProvider (later)
  -> evidence, artifact, receipt and checkpoint ledger
  -> independent verifier / recovery
  -> streamed status and artifacts back to Home Copilot
```

Use deferred tool exposure: provide the model only the relevant tool subset for the current step, normally under roughly twenty tools, while the policy layer retains the complete registry.

### 5.1 Durable entities

Use SQLite with transactions and migrations. Minimum entities:

- `investigations`, `investigation_versions`, `specs`, `questions`, `hypotheses`;
- `source_grants`, `source_fingerprints`, `semantic_mappings`, `metric_contracts`;
- `plan_versions`, `plan_steps`, `step_dependencies`, `task_runs`, `events`;
- `approvals`, `tool_calls`, `receipts`, `artifacts`, `checkpoints`, `rollback_records`;
- `decisions`, `limitations`, `unresolved_risks`, `evaluation_labels`.

Optimistic version checks prevent stale writes. Restart must preserve the complete task, pending approval, event cursor, artifacts, and recovery options.

### 5.2 Approval binding

An approval token is short-lived, one-use, and bound to:

`task_id + plan_version + tool_id + normalized_arguments_hash + source/workspace_grant_ids + expiry`

Changing any bound property requires a new approval. Destructive operations receive operation-specific confirmation even inside an approved plan.

### 5.3 Command and desktop execution

Current command execution has a contained working directory but no OS-level child-process sandbox. Therefore Python, pytest, npm scripts, and other subprocesses remain approval-required. Later Windows isolation must constrain filesystem, process tree, environment/secret inheritance, time, CPU/memory, and network.

Desktop automation is a separate later provider. Prefer native APIs/accessibility automation; use visual computer control only as fallback. Bind every action to a target application/window, observe the state after every action, and stop on unexpected UI or sensitive prompts.

## 6. Build roadmap

### Phase 17 — Unified durable task spine (first implementation)

Deliver one canonical task envelope, SQLite investigation/task storage, secure source grants, and Home Copilot routing to existing agent tools. Harden command approval and local-only authentication. No computer-use automation and no deletion in this phase.

Exit criteria:

- Plan produces a durable, versioned investigation and cannot mutate;
- Act executes only the exact approved version/arguments/grants;
- restart/resume and concurrent stale-write behavior are tested;
- selected local source is read in place with no hidden upload;
- arbitrary Python/npm execution cannot bypass approval;
- Home Copilot shows plan, approvals, progress, evidence, and terminal outcome.

### Phase 18 — Generic DS investigation engine

Add typed workflow nodes for the 14-stage lifecycle, backward transitions, semantic/metric contracts, dataset fingerprints, deterministic quality gates, evidence citations, and optional ML/causal gates. Reuse current engines rather than rebuilding them.

### Phase 19 — Safe workspace Act capability

Unify file patch/diff, verification, checkpoints, receipts, cancellation, recovery, and rollback. Introduce a genuine Windows execution sandbox before any lower-friction autonomous command policy.

### Phase 20 — Lean UI/backend consolidation

After feature parity and reference checks, delete unrendered studios/components and unmounted legacy APIs. Maintain a deletion manifest and prove builds/tests/package smoke tests before and after each removal wave.

### Phase 21 — Desktop application broker

Add window-targeted native/accessibility tools, screenshot/observation, action-specific approval, sensitive-field protection, loop limits, and recovery. Shell commands are not a substitute for this broker.

### Phase 22 — Evaluation and optimization

Create an unseen-task benchmark spanning domains, path edge cases, malformed data, semantic ambiguity, restarts, races, hostile prompts, leakage, false causal claims, and unsafe commands. Optimize prompts/tool selection/retrieval first.

### Phase 23 — Fine-tuning decision gate

Fine-tune only if measured residual failures are stable, trainable, and not better solved by tools, validation, retrieval, or prompts. Train from reviewed successful/failed traces with held-out tasks and safety regression tests. No customer data enters training without explicit governance and consent.

## 7. Keep, consolidate, delete

### Keep and integrate

- `backend/agent/*` typed tools, registry, containment, approvals, evidence and orchestration concepts;
- `backend/api/agent.py`, `backend/api/datasets.py`, `backend/dataset_engine/*`;
- Electron file/folder dialogs and Home Copilot Plan/Act surface;
- deterministic EDA/SQL/ML/time-series/streaming/governance/report engines;
- execution receipts and adversarial tests.

### Delete only after replacement proof

Candidate unrendered UI files total about 4,312 lines: `AgentStudio.jsx`, `WorkflowsStudio.jsx`, `GovernancePanel.jsx`, `DataGrid.jsx`, `Header.jsx`, `ObjectExplorer.jsx`, and `PropertiesPanel.jsx`; replace/remove their stale UI contract test in the same wave. Preserve any useful approval/evidence interaction in Home Copilot first.

Candidate unmounted backend files total about 3,529 lines: `backend/api/legacy.py`, `backend/api/intent.py`, `backend/api/execution.py`, and then `modules/template_engine.py` after dependency proof.

Defer `modules/domain_packs.py` because it has uncommitted user changes. Treat `backend/api/graph.py` separately: verify client dependencies before unmounting the placeholder route and retain useful DAG internals. Do not delete all upload APIs; keep explicit remote/browser import.

Deletion is never based only on a text search. Each wave requires import graph/reference evidence, focused tests, full relevant regression, Vite build, Electron launch smoke, and a recoverable atomic commit.

## 8. Adversarial acceptance matrix

Every phase tests from specification, not implementation shortcuts:

- null/empty/Unicode/very long/malformed/UNC/symlink/junction/traversal paths;
- changed source after plan, stale plan version, replayed/expired approval, altered tool args;
- restart during execution, duplicate clicks, cancellation races, out-of-order events;
- corrupt database/event data and disk-full/permission-denied behavior;
- CSV/Excel formula injection, prompt injection inside source files, malicious filenames;
- extreme row counts, schema drift, mixed types, timezone/unit ambiguity;
- target leakage, train/test contamination, class imbalance, unstable metrics;
- unsupported causal language, p-hacking/multiplicity, small samples;
- commands attempting access outside grants, secret exfiltration, network escape;
- destructive file/UI actions, wrong target window, unexpected dialogs;
- model/provider unavailable: fail visibly with resumable state, never fake success.

## 9. Observability and quality gates

For every step record inputs/fingerprints, plan/version, selected tool, normalized arguments, grant/approval, start/end time, stdout/stderr summary, outputs, verifier result, and rollback/checkpoint. User-visible status must distinguish planned, awaiting approval, running, blocked, failed, cancelled, verified, and rolled back.

Release gates:

- no mutation in Plan mode;
- no Act without exact approval binding;
- no raw command auto-approval without sandbox proof;
- no silent provider/model/upload fallback;
- no result claim without evidence artifact;
- no final “success” until independent verification passes;
- no deletion while user modifications overlap.

## 10. Research basis and cross-check

The supplied references were treated as workflow requirements and examples, not unquestioned empirical authority. The 14-stage lifecycle was cross-checked against official/primary guidance for MLOps, statistical/ML leakage, data integration, tool calling, sandboxing, approvals, computer use, Electron security, and AI risk management.

Primary research:

- OpenAI: [shell](https://developers.openai.com/api/docs/guides/tools-shell), [function calling](https://developers.openai.com/api/docs/guides/function-calling), [programmatic tool calling](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling), [environment security](https://developers.openai.com/api/docs/guides/agents-api/environments/security), [approvals](https://developers.openai.com/api/docs/guides/agents-api/sessions/approvals), [computer use](https://developers.openai.com/api/docs/guides/tools-computer-use), and [agent safety](https://developers.openai.com/api/docs/guides/agent-builder-safety). These support typed tools, sandbox/approval separation, target-scoped computer use, and treating external content as untrusted.
- Electron: [security](https://www.electronjs.org/docs/latest/tutorial/security), [native dialogs](https://www.electronjs.org/docs/latest/api/dialog), and [IPC](https://www.electronjs.org/docs/latest/tutorial/ipc), supporting a narrow preload bridge and native path selection.
- Lifecycle/risk: [Google Cloud MLOps](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning), [NIST AI RMF Core](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/), and [Microsoft TDSP](https://github.com/Azure/Microsoft-TDSP/blob/master/Docs/lifecycle-detail.md).
- Deterministic data work: [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html), [pandas merge guidance](https://pandas.pydata.org/docs/user_guide/merging.html), and [Polars lazy scanning](https://docs.pola.rs/user-guide/lazy/using/).
- Local model contracts: [Ollama structured outputs](https://registry.ollama.com/blog/structured-outputs) and [tool support](https://ollama.com/blog/tool-support).
- Source-content security: [OWASP prompt injection](https://genai.owasp.org/glossary/prompt-injection/).

## 11. Explicit non-goals

- No magical unrestricted administrator access.
- No hardcoded intent list tied to a single domain or dataset.
- No requirement that every investigation trains a model.
- No duplicated “studio” for each capability.
- No fine-tuning used to compensate for missing tools, unsafe policy, or weak evaluation.
- No background mutation, external sending, deletion, or security changes without an appropriate approval boundary.

## 12. Immediate next action

Execute `.gsd/phases/17/1-PLAN.md` as the first implementation wave. The wave is intentionally limited to durable task state, secure grants/policy, unified Home Copilot routing, and independent hostile tests. Phase 17 must pass before DS workflow expansion or UI/backend deletion begins.
