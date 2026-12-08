"""docs/PROVENANCE.md: when each pre-registered or frozen config was committed, and what git history and the access log show about the order of events (Phase 5).

    python -m src.provenance --out docs/PROVENANCE.md

Reads `git log` and results/shifted_access_log.csv only. It states what the commit dates, the commit ancestry and the log timestamps show, and nothing else.
Result files are not in git (results/ is untracked), and their file dates only show when the zip was unpacked, so they are not used as evidence.
Never imports shifted.py (it reads the log as a plain CSV).
"""
import argparse
import subprocess
from pathlib import Path

import pandas as pd

CONFIGS = [
    ("final_plan_rules.yaml", "selection rule v3 for the lab-only final design"),
    ("operating_point.yaml", "selection rule v1 (operating point)"),
    ("operating_point_v2.yaml", "selection rule v2 (operating point)"),
    ("calibration.yaml", "calibration, selective-prediction and hard-validation rules"),
    ("stress.yaml", "stress-test settings"),
    ("ood.yaml", "out-of-distribution test settings"),
    ("scoring.yaml", "scoring plan for the lab-only designs (hashed into the frozen lab-only plan)"),
    ("frozen_final.yaml", "FROZEN lab-only final plan (temperatures, tau, bias b, ensemble members)"),
    ("frozen_final.sha1", "hash of the frozen lab-only plan"),
    ("field_split.yaml", "rule for the field (PlantDoc) train/validation/test split"),
    ("field_adapt.yaml", "field-adaptation initial models, recipe grid and selection rule v4"),
    ("field_calibration.yaml", "field calibration, not-sure threshold and bias rules"),
    ("scoring_field.yaml", "scoring plan for the field-adapted model"),
    ("frozen_field.yaml", "FROZEN field-adapted plan"),
    ("frozen_field.sha1", "hash of the frozen field-adapted plan"),
    ("field_split.sha1", "hash of the saved field split"),
]


def git(*a) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def history(path: str) -> list:
    out = git("log", "--follow", "--format=%h|%aI|%s", "--", path)
    return [l.split("|", 2) for l in out.splitlines() if l]


def is_ancestor(a: str, b: str) -> bool:
    return subprocess.run(["git", "merge-base", "--is-ancestor", a, b], capture_output=True).returncode == 0


def commit_known(c: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", c + "^{commit}"], capture_output=True).returncode == 0


def build(results="results") -> str:
    L = ["# Provenance of the frozen and pre-registered configs\n",
         "Written by `python -m src.provenance` from `git log` and `results/shifted_access_log.csv`. Dates are the author dates stored in git (local time of the author, offset shown). "
         "`results/` is not in git, and the date on a result file only shows when the zip was unpacked on this laptop, so result-file dates are not used here. "
         "'Ancestor' means the config's first commit is part of the history of the commit that did the scoring, so the config already existed in that code.\n"]
    L.append("## 1. Commits per config\n")
    L.append("| Config | What it is | First commit | Date of first commit | Later commits | Subject of first commit |\n|---|---|---|---|---|---|")
    first = {}
    for f, what in CONFIGS:
        h = history(f"configs/{f}")
        if not h:
            L.append(f"| configs/{f} | {what} | not in git history | - | - | - |")
            continue
        old = h[-1]
        first[f] = old
        later = ", ".join(f"{x[0]} ({x[1][:10]})" for x in h[:-1]) or "none"
        L.append(f"| configs/{f} | {what} | {old[0]} | {old[1]} | {later} | {old[2][:110]} |")
    L.append("\nFor configs with later commits, the subject of each later commit:\n")
    for f, _ in CONFIGS:
        h = history(f"configs/{f}")
        for x in h[:-1]:
            L.append(f"- configs/{f}, {x[0]} ({x[1]}): {x[2][:160]}")
    log = Path(results) / "shifted_access_log.csv"
    L.append("\n## 2. When the PlantDoc set was scored, and which configs existed then\n")
    if not log.exists():
        L.append("not available: results/shifted_access_log.csv does not exist.\n")
        return "\n".join(L) + "\n"
    d = pd.read_csv(log, dtype=str).fillna("")
    L.append(f"The access log has {len(d)} scoring rows (file lines including the header: {len(d) + 1}). Each row records the git commit of the code that did the scoring and a timestamp without a time zone. "
             "Rows are grouped below by that commit and by day.\n")
    L.append("| Scoring commit | Commit date | Log day | Rows | Experiments (first seeds listed) |\n|---|---|---|---|---|")
    d["day"] = d["timestamp"].str[:10]
    groups = d.groupby(["git_commit", "day"], sort=False)
    for (c, day), g in groups:
        cd = git("show", "-s", "--format=%aI", c) if commit_known(c) else "commit not found in this clone"
        names = sorted(set(g["experiment"]))
        L.append(f"| {c} | {cd} | {day} | {len(g)} | {', '.join(names)} |")
    L.append("\nIf the log timestamps are UTC, the time between the scoring commit and the first row it scored is:\n")
    for c, g in d.groupby("git_commit", sort=False):
        if commit_known(c):
            ct = pd.Timestamp(git("show", "-s", "--format=%aI", c)).tz_convert("UTC").tz_localize(None)
            gap = (pd.Timestamp(g["timestamp"].min()) - ct).total_seconds() / 60
            L.append(f"- {c}: commit time {ct:%Y-%m-%d %H:%M} UTC, first scored row {g['timestamp'].min()}, difference {gap:.0f} minutes ({'after' if gap >= 0 else 'BEFORE'} the commit).")
    L.append("\n### Which configs were already committed in the code that scored each group\n")
    L.append("| Scoring commit | Rows | " + " | ".join(f.replace(".yaml", "").replace(".sha1", " sha1") for f, _ in CONFIGS if f in first and f.endswith(".yaml")) + " |")
    L.append("|---|---|" + "---|" * len([1 for f, _ in CONFIGS if f in first and f.endswith(".yaml")]))
    for c, g in d.groupby("git_commit", sort=False):
        cells = []
        for f, _ in CONFIGS:
            if f in first and f.endswith(".yaml"):
                cells.append(("committed before" if is_ancestor(first[f][0], c) else "NOT an ancestor") if commit_known(c) else "unknown")
        L.append(f"| {c} | {len(g)} | " + " | ".join(cells) + " |")
    L.append("\n'committed before' = the config's first commit is an ancestor of the scoring commit. 'NOT an ancestor' = the scoring code was older than the config's first commit "
             "(or on a different line of history), so the config did not yet exist when those rows were scored.\n")
    L.append("## 3. Order of events, as the files show it\n")
    ev = []
    for f, what in CONFIGS:
        if f in first:
            ev.append((first[f][1], f"commit {first[f][0]}: configs/{f} first committed ({what})"))
    for (c, day), g in groups:
        ts = g["timestamp"]
        ev.append((ts.min(), f"access log: {len(g)} scoring rows with code commit {c}, log timestamps {ts.min()} to {ts.max()} (no time zone stored)"))
    for k, line in sorted(ev, key=lambda x: x[0]):
        L.append(f"- {k[:19]}  {line}")
    L.append("\nThe commit dates carry an offset (+05:00 = Pakistan time); the log timestamps do not. Kaggle machines usually run on UTC, which would put a log time five hours earlier than the same moment in Pakistan time, "
             "but the log does not say, so the merged list above is only exact to within that offset.\n")
    L.append("## 4. What the files show about the selection rules v1, v2 and v3\n")
    p = Path(results)
    for rel, key in (("operating_point_v2.json", "v1_winner"), ("final_design.json", "rule")):
        f = p / rel
        if f.exists():
            import json
            j = json.loads(f.read_text())
            L.append(f"- `results/{rel}` contains: " + ", ".join(f"{k} = {j[k]}" for k in ("rule", "v1_winner", "winner", "best_clean_design", "best_distorted_design") if k in j and isinstance(j[k], str)) + ".")
    L.append("- The v1 rule file (operating_point.yaml) was committed first, v2 (operating_point_v2.yaml) next and the v3 rule (final_plan_rules.yaml) last (dates in section 1). "
             "The v2 result file names the v1 winner, so v2 was written after the v1 result existed. The v3 file's own commit subject says it was pre-registered; the sensitivity of the v3 winner to the tolerance is in `results/final_design.json` (key `sensitivity`).")
    L.append("- The first PlantDoc scorings in the log (round one: a0 to a4 designs) carry an older code commit than every selection-rule file; compare the table in section 2.\n")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/PROVENANCE.md")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(build(a.results))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
