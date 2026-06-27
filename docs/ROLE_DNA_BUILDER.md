# Role DNA Builder

Role DNA Builder has two modes.

Structured mode:

- Upload a JSON JD DNA file.
- The JSON is stored as `jd_dna_input.json`.
- The reviewed copy is saved as `jd_dna_compiled.json`.

Natural-language mode:

- Paste hiring needs in plain English.
- The deterministic offline compiler extracts must-have capabilities, nice-to-have capabilities, semantic aliases, evidence clusters, risk flags, verification focus, archetype targets, and behavioral priorities.
- The compiler carries the existing scoring configuration through unchanged so ranking remains deterministic.

Optional assistive AI is intentionally not required for the core workflow. If enabled in the future, it should only draft structure for user review. It must not score candidates or silently alter ranking.
