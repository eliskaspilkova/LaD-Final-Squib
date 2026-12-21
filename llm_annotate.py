import argparse
import json
import re
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).parent
URL = "http://localhost:8080/v1/chat/completions"
NAMES = {"1": "Ella", "2": "Eddie"}  # transcript tier "Speaker 1" / "Speaker 2"
TASKS = {
    "da": {
        "prefix": "Golden Label DA",
        "labels": [
            "STATEMENT", "QUESTION", "ANSWER", "ACKNOWLEDGEMENT", "DIRECTIVE",
            "REPAIR", "EXPRESSIVE", "APOLOGY", "GREETING", "GOODBYE", "OTHER",
        ],
    },
    "repair": {
        "prefix": "Golden Label Repair",
        "labels": ["REPETITION", "REPLACEMENT", "SEARCHING", "MARKING", "X"],
    },
}
TIME_COL = re.compile(r"^\d+:\d\d:\d\d\.\d{3}$")
TIMECODE_ONLY = re.compile(r"^\d+:\d\d:\d\d[:.]\d+$")


def to_seconds(clock: str) -> float:
    h, m, s = clock.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def normalise(raw, labels):
    text = re.sub(r'[\s/"]', "", str(raw)).upper().split("(")[0]
    if text.startswith("BACKCHANNEL"):
        return "ACKNOWLEDGEMENT" if "ACKNOWLEDGEMENT" in labels else "INVALID"
    if text == "X":
        return "X" if "X" in labels else "INVALID"
    for label in labels:
        if label != "X" and text.startswith(label):
            return label
    return "INVALID"


def read_tsv_export(path, tier_names):
    """Return [(speaker, start_seconds, text)] for tab-delimited ELAN exports."""
    wanted = set(tier_names)
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            tier = parts[0].strip()
            if tier == "default" or tier not in wanted:
                continue
            time_cols = [i for i, p in enumerate(parts) if TIME_COL.match(p.strip())]
            if len(time_cols) < 2:
                continue
            speaker = parts[1].strip() if len(parts) > 1 else ""
            start = to_seconds(parts[time_cols[0]].strip())
            text = parts[-1].strip()
            if TIMECODE_ONLY.match(text):
                text = ""
            rows.append((speaker, start, text))
    return rows


def ask(model, system, user, temp, seed):
    body = {
        "model": model,
        "stream": False,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temp,
        "seed": seed,
        "max_tokens": 600,
    }
    request = urllib.request.Request(
        URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=600) as response:
        return json.load(response)["choices"][0]["message"]["content"]


p = argparse.ArgumentParser()
p.add_argument("--model", default="local-model", help="name written in the log")
p.add_argument("--task", choices=TASKS, required=True)
p.add_argument("--prompt", required=True)
p.add_argument("--temp", type=float, default=0.2)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--limit", type=int, default=0, help="only the first N utterances")
p.add_argument("--chunk", type=int, default=8)
p.add_argument("--gold", help="export with gold labels (defaults to --transcript)")
p.add_argument("--gold-prefix", help="override tier prefix, e.g. 'Ella Dialogue Act Annotation Labels Original'")
p.add_argument("--transcript", default=str(HERE / "transcript.txt"))
args = p.parse_args()

task = TASKS[args.task]
labels = task["labels"]
gold_path = Path(args.gold) if args.gold else Path(args.transcript)

talk_raw = read_tsv_export(args.transcript, ["Speaker 1", "Speaker 2"])
talk = sorted(
    [
        (NAMES.get(speaker, speaker), start, text)
        for speaker, start, text in talk_raw
        if speaker in NAMES or speaker in NAMES.values()
    ],
    key=lambda r: r[1],
)

if args.gold_prefix:
    gold_tiers = [args.gold_prefix]
else:
    gold_tiers = [f"{task['prefix']} {speaker}" for speaker in NAMES.values()]

gold = read_tsv_export(gold_path, gold_tiers)
if not talk or not gold:
    raise SystemExit(
        f"Found {len(talk)} utterances and {len(gold)} labels. "
        f"Check transcript ({args.transcript}) and gold tiers ({gold_tiers})."
    )

items = []
for i, (speaker, start, text) in enumerate(talk, 1):
    close = [g for g in gold if g[0] == speaker and abs(g[1] - start) < 0.1]
    if len(close) != 1:
        raise SystemExit(f"Expected 1 gold label for {speaker} at {start:.3f}s, got {len(close)}")
    items.append({
        "id": i,
        "speaker": speaker,
        "start": start,
        "text": text,
        "human": normalise(close[0][2], labels),
    })

targets = items[: args.limit] if args.limit else items

system = "\n".join(
    line for line in Path(args.prompt).read_text(encoding="utf-8").splitlines()
    if not line.startswith("#")
)
raw_log, predicted = [], {}
for first in range(0, len(targets), args.chunk):
    chunk = targets[first : first + args.chunk]
    lo, hi = chunk[0]["id"] - 1, chunk[-1]["id"]
    show = lambda rows: "\n".join(f"{r['id']}. {r['speaker']}: {r['text']}" for r in rows) or "(none)"
    previous = "\n".join(
        f"{r['id']}. {predicted.get(r['id'], '?')}" for r in items[max(0, lo - 4) : lo]
    )
    user = (
        f"Context before (do not label):\n{show(items[max(0, lo - 4):lo])}\n"
        f"Your labels for that context:\n{previous or '(none)'}\n\n"
        f"TARGET utterances (label each):\n{show(chunk)}\n\n"
        f"Context after (do not label):\n{show(items[hi:hi + 2])}"
    )
    reply = ask(args.model, system, user, args.temp, args.seed)
    raw_log.append({"input": user, "output": reply})
    try:
        answers = json.loads(reply)["annotations"]
        wanted = {r["id"] for r in chunk}
        for a in answers:
            if int(a["id"]) in wanted:
                predicted[int(a["id"])] = normalise(a["label"], labels)
    except (ValueError, KeyError, TypeError) as error:
        print(f"Unreadable reply for ids {lo + 1}-{hi}: {error}")
    print(f"done {hi}/{len(targets)}")

table = pd.DataFrame(targets)
table["llm"] = [predicted.get(r["id"], "INVALID") for r in targets]
table["agree"] = table["human"] == table["llm"]

run = f"{args.task}_{Path(args.prompt).stem}_t{args.temp}_s{args.seed}_{datetime.now():%H%M%S}"
out = HERE / "runs"
out.mkdir(exist_ok=True)
table.to_csv(out / f"{run}.csv", index=False, encoding="utf-8-sig")
(out / f"{run}_raw.json").write_text(
    json.dumps({"model": args.model, "system": system, "calls": raw_log}, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

kappa = cohen_kappa_score(table["human"], table["llm"])
row = {
    "run": run,
    "model": args.model,
    "task": args.task,
    "prompt": args.prompt,
    "temperature": args.temp,
    "seed": args.seed,
    "n": len(table),
    "accuracy": round(table["agree"].mean(), 3),
    "kappa": round(kappa, 3),
    "invalid": int((table["llm"] == "INVALID").sum()),
}
log = out / "log.csv"
pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
print(row)
print(table[~table["agree"]][["id", "speaker", "human", "llm", "text"]].to_string(index=False))