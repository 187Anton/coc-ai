# COC-AI conventions

## Language and style

- Write identifiers, comments, docstrings, test names, logs, error messages, UI text, documentation, commits, issues and pull requests in English. Reply to the user in the language they use.
- Use plain, neutral wording. State what works, what was measured and what remains uncertain. Skip rhetorical questions and promotional language.
- Apply these rules to new and revised content. Keep translations of unrelated files separate. Preserve external names, serialized keys, imported data and intentional translations.
- Prefer descriptive names and straightforward control flow. Comment only when a constraint, assumption or design choice would otherwise be hard to infer. Omit line-by-line narration, commented-out code and change history.

## Changes and tests

- Keep changes focused. Follow local formatting and avoid unrelated rewrites. Update the relevant documentation when behavior or commands change.
- Add a regression test for bug fixes when practical. Run the relevant checks from the repository root and report any checks you could not run.
- Use `python3 -B -m unittest discover -s tests` in the training environment. For editor changes, run the affected `editor/test_*.py` or `editor/test_*.cjs` files with Python or Node.js.
- Keep credentials, screenshots, drafts, device exports, model checkpoints and local run outputs out of Git.

## Training and evaluation

- Give the planner and controller only information available to the player at that point in the battle. Keep experiments using hidden simulator state separate and label them explicitly.
- Split data by original layout. Keep rotations and reflections in the same split. Use training data for fitting, validation for model selection and the held-out test set for final evaluation.
- Compare strategies on the same layouts with matching seeds and simulation budgets. Report stars first, then destruction. Count distinct layouts separately from repeated trials.
