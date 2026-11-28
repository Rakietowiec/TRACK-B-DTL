# Notes for Claude

This is Pat's Digital Talent Lab Track B project. Read notes/ROADMAP.md and notes/DECISIONS.md at the
start of every session: the roadmap says where the project stands, the decision log says what is
settled. notes/STEPS.md has the mini-tasks, literature and options for each step.

## Working rules

- Pat makes the decisions. Propose options with evidence (from runs on the data or from the
  literature), then wait for Pat's choice before changing direction. Record each decision in
  notes/DECISIONS.md and update notes/ROADMAP.md when a stage or question moves.
- Record changes as history, never by overwriting. When a method, script or decision changes,
  keep what it was: a decision gets a History entry and, if replaced, "Superseded by"; a method
  or script gets an entry in notes/HISTORY.md (what the version did, what was tried next, what worked
  better and why) and its own commit, so the old version can be recovered. Retired code goes to
  `archive/`. This is for the work itself (methods, code, analysis), not admin such as dates.
- Go step by step, and explain what code does and why: Pat reviews everything.
- Build from scratch. Don't open or reuse Pat's earlier Track B work while building; its results
  are used only in Stage 7.
- Use standard libraries. Don't hand-write a replacement for a library that does the job.
- Ask before installing anything. Use the virtual environment `~/.venvs/dtl` (in WSL).
- Never commit the data or files computed from it (caches, tables, `out/`). The data lives in
  `data/` (ignored by git); scripts print or save aggregated numbers only, and only summary
  results written into the notes are committed.
- Don't use computer use (screenshots, clicking) on Pat's computer.

## Facts that are easy to get wrong

- Environment: Windows with WSL (Ubuntu); Windows files are under `/mnt/c/`. The repository is
  cloned with GitHub Desktop on the Windows side.
- Pat and Claude both work on `main`. Pull before starting; commit each change on its own.
- Timestamps in the data are UTC; local time is UTC+05:30 (`LOCAL_TZ` in `load.py`).
- A missing row means the camera sent nothing for that bin, not zero traffic.
- `avg_speed_kmh` is raw camera speed, before calibration.
- Analyses take speed and volume from `clean.trusted_tables` (every cleaning rule at once), not
  straight from `tables.camera_tables`. Twice a fault left in the data distorted city-wide results.
- `avg_speed_kmh` averages over moving vehicles only; it is empty when no vehicle moved.
- A camera can report rows while seeing almost nothing (blind), and a blind camera sends few rows.
- There are two camera families (with and without the dropout). They measure speed differently,
  and each family's cameras agree with each other, not with the other family. An average over
  all cameras is not a "city-wide" signal.
- A number goes into the notes only if a script in the repository prints it; otherwise say where
  it came from.
- With 2 or 3 days per day type, a pattern is easily bent by one bad episode, and departures of
  weekend days mirror each other. Check findings on ordinary weekdays too.
