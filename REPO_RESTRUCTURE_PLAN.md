# Automation-Agent Repository Structure

```text
Automation-Agent/
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── src/
│   └── automation_agent/
│       ├── vision/
│       ├── state/
│       ├── decision/
│       ├── execution/
│       ├── database/
│       └── main.py
├── tests/
├── docs/
├── assets/
├── scripts/
└── archive/
    ├── legacy_versions/
    └── prototypes/
```

## Phase 1: Clarify the presentation

- Replace game-first branding with an automation-framework overview.
- Describe live automation in setup and safety sections. Lead with vision, state detection, workflow orchestration, testing, recovery, and SQLite.
- Include a concise architecture diagram and recruiter-focused technology list.

## Phase 2: Create package boundaries

- Add `src/automation_agent/`.
- Move stable implementation modules into `vision`, `state`, `decision`, `execution`, and `database` packages.
- Keep `main.py` as the application entry point.
- Add imports and configuration only after a dependency and test baseline is established.

## Phase 3: Organize evidence

- Keep current tests in `tests/`.
- Move long-form implementation notes into `docs/`.
- Move screenshots and templates into `assets/`.
- Move setup and diagnostics helpers into `scripts/`.
- Move superseded versioned implementation files and prototypes into `archive/`.

## Phase 4: Preserve behavior

- Preserve live input and fail-closed guards.
- Preserve existing module entry points until import updates are complete and tested.
- Run targeted offline tests before moving shared modules.
- Run the full offline suite when the import migration is complete.
- Do not claim a live round as completed unless live scorecard and hole evidence is verified.
