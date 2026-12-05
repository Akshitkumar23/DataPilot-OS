---
phase: 26
package: 26-06C
completed_at: 2026-12-03
status: complete
---

# 26-06C Summary: Desktop run ownership and budgets

## Result

- Extracted the production desktop lifecycle into one `backend.desktop.service.DesktopService` singleton shared by FastAPI and Copilot.
- Added a Windows named-mutex writer lease. A second process cannot mutate the desktop while another run owns it, and Windows abandons the mutex when the owner process dies.
- Added atomic, cross-process durable run state with an 8-action, 60-second, two-no-progress budget.
- Persisted the action count and `dispatching` state before worker input. An interrupted input becomes `needs_attention`; it is never silently replayed.
- Enforced one action per observation, exact run ownership, target/policy revalidation, and the UIA worker's typed `tree_changed` or `property/equals` postconditions.
- Added explicit close/cancel lifecycle API plus terminal/expired-owner reaping before another run can acquire the desktop.
- API and Copilot now pass the real run ID to the same service. Registered desktop tools no longer import or call `DesktopBroker` directly.

## Files

- `backend/desktop/policy.py`
- `backend/desktop/service.py`
- `backend/api/desktop.py`
- `backend/agent/copilot_tools.py`
- `tests/test_desktop_loop_control.py`
- `tests/test_desktop_tools_integration.py`

## Verification evidence

- C1 plan gate: `26 passed in 6.53s`
- C2 plan gate: `40 passed in 7.50s`
- Final desktop/policy/identity/API/Copilot/adversarial gate: `58 passed in 8.22s`
- Broader desktop + command/MCP process regression: `80 passed in 9.93s`
- Cross-process Windows tests prove both mutual exclusion and abandoned-owner recovery.
- Python compileall: exit 0.
- Scoped `git diff --check`: exit 0.

## Preservation and staging

No staging or commit was performed. Several owned integration files were already large dirty or untracked user work; committing them atomically without capturing unrelated changes was not provably safe.

## Honest limits

- Physical pointer injection remains disabled until its exact Windows provider is verified.
- UIA still requires an unlocked, same-integrity interactive desktop and refuses UAC/secure-desktop surfaces.
- Terminal Copilot runs release immediately through the explicit close endpoint when called; otherwise the service reaps the terminal/expired owner before the next desktop mutation.

