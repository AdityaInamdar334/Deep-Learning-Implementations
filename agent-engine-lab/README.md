# Contract-first engine laboratory

Python 3.10+; no packages or API keys. This is a teaching analogue, not Basalt or a real AI-agent benchmark.

## 1. Run the baseline

`python -m unittest -v`

Read AGENTS.md first. Trace the hierarchy test: a child at local x=3 under a parent at x=10 must see world x=13 even during destruction.

## 2. Reproduce an architectural bug

Run `python mutate.py`. It creates isolated temporary copies of the source and inserts one deliberate defect at a time, then executes the unchanged tests. Inspect the failing test names and restore the original behavior. The baseline is never modified.

## 3. Follow the command path

Open a Python shell:

```python
from engine import Editor
e = Editor()
i = e.world.create(x=2, velocity=60)
e.rpc('editor.move', {'i': i, 'x': 4})
e.rpc('play.start', {})
print(e.rpc('play.step', {'count': 3}))
e.rpc('play.stop', {})
print(e.world.world_x(i))
e.undo()
print(e.world.world_x(i))
```

Expected positions: 7 in play, 4 after stopping, 2 after undo. The UI and RPC are two entry points into the same command, not two separate implementations.

## 4. Review as an independent engineer

Write a reproduction for a callback throwing during flush. Current implementation does not guarantee rollback or exactly-once notification after callback failure. Decide whether to reject throwing callbacks, isolate exceptions, or add a journal. Document the chosen semantics before coding. Add a test. Do not change an assertion just to make it pass.

## 5. Add a real agent (optional)

Give your coding agent only the contract and task: add velocity editing with undo. Ask it to modify the implementation in a branch. Give a fresh reviewer the diff and contract without the author's explanation. Run the unchanged tests, add human-reviewed edge cases, and compare behavior. No model is called by this lab. Use a sandbox and do not grant production credentials.

## 6. Research extensions

Test generated hierarchies against a reference traversal; replace recursive depth computation with iterative traversal; validate numeric input and RPC schemas; add transactional commands and undo for create/delete; implement a fixed-tick accumulator and deterministic replay; evaluate independent reviewers versus same-model reviewers using hidden tests. Report total compute, agent cost, review time, surviving defects and test changes.
