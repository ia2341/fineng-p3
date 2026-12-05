# fineng-p3

15.456 Financial Engineering (MIT Sloan, Fall 2026), Project 3: "Hedge the Put, Defend the Price". Team: Wonjun Jo, Shaurik Deshpande, Ishaan Agrawal. Due Wed 9 Dec 2026, 9:00 am.

The desk is short three one-year American knock-out puts (VTI, GLD, XLK), hedges each with its fund and cash at 50 bp per trade, and must report the hedge, its cost and leftover risk, the required premium P* against the premium received, a test on past data, and the same for the three held as one book.

- `DECISIONS.md`: how to run, which script produces each number, and the dated decision log.
- `AGENTS.md`: context for team members and AI agents (contract notation, hard rules, working plan, open questions).
- `config.toml`: every contract value, seed, path count and data file hash.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

## Layout

```
AGENTS.md  DECISIONS.md  README.md  config.toml  requirements.txt  run_all.py
data/raw/          untouched downloads, with SOURCES.md
data/processed/    cleaned series written by code (not tracked)
src/               shared code: config, run records, loaders; later the engine, models, policies
scripts/           numbered steps NN_*.py, run in order by run_all.py; _template.py to copy
tests/             pytest: contract values, data hashes and cutoff, run records
outputs/           tables/, figures/, numbers/, runs/ (tracked); cache/ (not tracked)
report/  slides/   report and deck sources; report/numbers.tex is generated
ai_notebook/       one record per AI session, for the AI-use appendix
course_kit/        lecture replication code (LSMC, DP), for reference
```
