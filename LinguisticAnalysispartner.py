"""
Descriptive corpus statistics for annotator 2 (partner)

Reads ELAN tab-delimited exports and writes a text report with the descriptive
statistics of the corpus (counts of utterances, words, labels, turns and overlaps).

"""
# import of libraries
import re
import sys
from collections import Counter

DA_PATH = "C:/Users/elisk/OneDrive/Desktop/A3/A2dialogueactspartnercleaned.txt"      # the dialogue act tiers
REPAIR_PATH = "C:/Users/elisk/OneDrive/Desktop/A3/A2repairpartner.txt"  # the repair tiers 
OUTPUT_PATH = "C:/Users/elisk/OneDrive/Desktop/A3/results/results_annotator2.txt"  


# Settings 
SPEAKERS = {"Ella": "Speaker 1", "Eddie": "Speaker 2"}   # speaker name -> name of the transcription tier
LAUGHTER = {"ha", "ho"}                                  # laughter particles, not counted as words
FILLED_PAUSES = ["ehm", "umm", "uhm", "um", "uhmm", "eh"]
SELF_REPAIR = {"REPETITION", "REPLACEMENT", "SEARCHING"}  # MARKING is partner-initiated, so not included
REPAIR_LABELS = ["X", "REPETITION", "REPLACEMENT", "SEARCHING", "MARKING"]

# normalisation of labels
DA_CANONICAL = {
    "STATEMENT": "STATEMENT",
    "QUESTION": "QUESTION",
    "ANSWER": "ANSWER",
    "ACKNOWLEDGEMENTBACKCHANNEL": "ACKNOWLEDGEMENT / BACKCHANNEL",
    "DIRECTIVEREQUEST": "DIRECTIVE / REQUEST",
    "REPAIRCLARIFICATION": "REPAIR / CLARIFICATION",
    "EXPRESSIVEEMOTIVE": "EXPRESSIVE / EMOTIVE",
    "APOLOGY": "APOLOGY",
    "GREETING": "GREETING",
    "GOODBYECLOSING": "GOODBYE / CLOSING",
    "OTHER": "OTHER",
}

lines = []           # colllects lines


def report(text=""):
    """Print a line on the screen and keep it for the output file."""
    print(text)
    lines.append(text)


TIME = re.compile(r"^\d+:\d\d:\d\d\.\d{3}$")          
TIMECODE_ONLY = re.compile(r"^\d+:\d\d:\d\d[:.]\d+$")   


def to_seconds(clock):
    """Turn 00:01:41.193 into seconds (101.193)."""
    hours, minutes, seconds = clock.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def read_export(path):
    """Reading ELAN tab-delimited export.
        Returns a dictionary: tier name -> list of annotations (begin, end, text).
        The first column is the tier name, the first two columns are the begin and end time, and the last column is the text."""
    tiers = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if parts[0] == "default":
                continue
            time_columns = [i for i, p in enumerate(parts) if TIME.match(p.strip())]
            if len(time_columns) < 2:
                continue
            text = parts[-1]
            if TIMECODE_ONLY.match(text.strip()):   # the annotation text was empty
                text = ""
            row = {"begin": to_seconds(parts[time_columns[0]].strip()),
                   "end": to_seconds(parts[time_columns[1]].strip()), "text": text}
            tiers.setdefault(parts[0], []).append(row)
    if not tiers:
        print("No annotations could be read from " + path)
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            for _ in range(3):
                print("  " + repr(f.readline())[:300])
        sys.exit(1)
    return tiers


def get_tier(tiers, name, path):
    """Return one tier, or stop with a clear message if it does not exist."""
    if name not in tiers:
        sys.exit("Tier '" + name + "' not found in " + path + ". Tiers found: " + ", ".join(tiers))
    return tiers[name]


def clean_da(label):
    """Map a dialogue act label to its standard spelling (or mark it as unknown)."""
    letters = re.sub(r"[^A-Z]", "", label.upper())
    if letters == "":
        return "(EMPTY)"
    return DA_CANONICAL.get(letters, "UNKNOWN: " + label.strip())


def tokenize(text):
    """Split a transcribed utterance into lowercase words."""
    text = text.lower()
    text = re.sub(r"\.hhh|\(\.+\)|\(,\)", " ", text)   # inbreaths and pause markers
    text = re.sub(r"\(\s*\)", " ", text)                # unintelligible stretches
    text = re.sub(r"[\[\]()#°↑↓]", " ", text)           # brackets, hash signs, degree signs, arrows
    text = re.sub(r":+", "", text)                      # colons mark lengthening: goo:d -> good
    text = re.sub(r"[^\w' ]", " ", text)                # all other punctuation, apostrophes stay
    return text.split()

da_tiers = read_export(DA_PATH)
rep_tiers = read_export(REPAIR_PATH)

# Combining the transcription, the dialogue act and the repair annotation.
# The three tiers are matched by their order, because their time stamps differ by a few milliseconds.
utterances = []
problems = []
changed_labels = set()
for speaker, tier_name in SPEAKERS.items():
    transcript = get_tier(da_tiers, tier_name, DA_PATH)
    da = get_tier(da_tiers, speaker + " Dialogue Act Annotation Labels", DA_PATH)
    repair = get_tier(rep_tiers, speaker + " Repair Annotation", REPAIR_PATH)
    transcript_2 = get_tier(rep_tiers, tier_name, REPAIR_PATH)
    if not (len(transcript) == len(da) == len(repair) == len(transcript_2)):
        sys.exit("The tiers of " + speaker + " have different numbers of annotations.")
    for i, row in enumerate(transcript):
        if row["text"].strip() != transcript_2[i]["text"].strip():
            problems.append("Transcription differs between the two files: " + speaker + " at " + str(row["begin"]) + " s")
        label = clean_da(da[i]["text"])
        if label != da[i]["text"]:
            changed_labels.add(da[i]["text"])
        utterances.append({
            "speaker": speaker, "begin": row["begin"], "end": row["end"],
            "text": row["text"].strip(), "da": label, "repair": repair[i]["text"].strip(),
        })

# Putting the utterances of both speakers in the order of their begin time.
utterances.sort(key=lambda u: (u["begin"], u["end"]))

for u in utterances:
    if u["da"] == "(EMPTY)":
        problems.append("Empty dialogue act label: " + u["speaker"] + " at " + str(u["begin"]) + " s")
    if u["da"].startswith("UNKNOWN"):
        problems.append(u["da"] + " (" + u["speaker"] + " at " + str(u["begin"]) + " s)")
    if u["repair"] not in REPAIR_LABELS:
        problems.append("Unknown repair label '" + u["repair"] + "' (" + u["speaker"] + " at " + str(u["begin"]) + " s)")

report("CORPUS STATISTICS")
report("Dialogue act file: " + DA_PATH)
report("Repair file:       " + REPAIR_PATH)
report()

# size
report("1. SIZE")
report("Utterances: " + str(len(utterances)) + "  (" + ", ".join(
    s + ": " + str(sum(u["speaker"] == s for u in utterances)) for s in SPEAKERS) + ")")
report("Recording length (end of last annotation): " + str(round(max(u["end"] for u in utterances), 3)) + " s")
report()

# words
report("2. WORD TOKENS AND TYPES (lowercase, no pauses, inbreaths, unintelligible stretches, laughter)")
all_words = Counter()
total_tokens = 0
for speaker in SPEAKERS:
    words = []
    laughter = 0
    for u in utterances:
        if u["speaker"] == speaker:
            for w in tokenize(u["text"]):
                if w in LAUGHTER:
                    laughter += 1
                else:
                    words.append(w)
    all_words.update(words)
    total_tokens += len(words)
    report(speaker + ": " + str(len(words)) + " tokens, " + str(len(set(words))) + " types, "
           + str(laughter) + " laughter particles left out")
report("Total: " + str(total_tokens) + " tokens, " + str(len(all_words)) + " types")
share = ", ".join(s + " " + str(round(100 * sum(1 for u in utterances if u["speaker"] == s
                  for w in tokenize(u["text"]) if w not in LAUGHTER) / total_tokens)) + "%" for s in SPEAKERS)
report("Share of tokens: " + share)
report("Mean utterance length: " + str(round(total_tokens / len(utterances), 2)) + " tokens")
report("Most frequent word forms: " + ", ".join(w + " (" + str(n) + ")" for w, n in all_words.most_common(15)))
pause_counts = {p: all_words[p] for p in FILLED_PAUSES}
report("Filled pauses: " + ", ".join(p + " " + str(n) for p, n in pause_counts.items())
       + "  -> total " + str(sum(pause_counts.values())))
report()

# labels
report("3. DIALOGUE ACT LABELS (standard spelling)")
report("All: " + ", ".join(l + " " + str(n) for l, n in Counter(u["da"] for u in utterances).most_common()))
for speaker in SPEAKERS:
    report(speaker + ": " + ", ".join(l + " " + str(n) for l, n in
           Counter(u["da"] for u in utterances if u["speaker"] == speaker).most_common()))
report()
report("4. REPAIR LABELS")
for name, group in [("All", utterances)] + [(s, [u for u in utterances if u["speaker"] == s]) for s in SPEAKERS]:
    counts = Counter(u["repair"] for u in group)
    with_repair = sum(n for l, n in counts.items() if l != "X")
    report(name + ": " + ", ".join(l + " " + str(counts[l]) for l in REPAIR_LABELS)
           + "  -> " + str(with_repair) + " utterances with a repair label, "
           + str(sum(counts[l] for l in SELF_REPAIR)) + " of them self-repairs")
report()

# turns
# A new turn starts whenever the speaker differs from the speaker of the previous utterance.
turns = []
for u in utterances:
    if turns and turns[-1][0]["speaker"] == u["speaker"]:
        turns[-1].append(u)
    else:
        turns.append([u])
report("5. TURNS (a turn = consecutive utterances of one speaker, ordered by begin time)")
report("Turns: " + str(len(turns)) + "  (" + ", ".join(
    s + ": " + str(sum(t[0]["speaker"] == s for t in turns)) for s in SPEAKERS) + ")")
report("Number of utterances per turn: " + ", ".join(
    str(k) + " utt. -> " + str(n) + " turn(s)" for k, n in sorted(Counter(len(t) for t in turns).items())))
repair_turns = [t for t in turns if any(u["repair"] in SELF_REPAIR for u in t)]
report("Turns with a self-repair: " + str(len(repair_turns)) + "  (" + ", ".join(
    s + ": " + str(sum(t[0]["speaker"] == s for t in repair_turns)) for s in SPEAKERS) + ")")
report("Turns with MARKING: " + str(sum(any(u["repair"] == "MARKING" for u in t) for t in turns)))
report("Self-repair turns in detail:")
for t in repair_turns:
    labels = [u["repair"] for u in t if u["repair"] != "X"]
    report("  turn " + str(turns.index(t) + 1) + ", " + t[0]["speaker"] + ", starts at "
           + str(round(t[0]["begin"], 2)) + " s: " + ", ".join(labels))
report()

# overlap
report("6. OVERLAP")
report("Utterances with square brackets in the transcription: " + str(sum("[" in u["text"] for u in utterances)))
changes = 0
overlapping = 0
for previous, current in zip(utterances, utterances[1:]):
    if previous["speaker"] != current["speaker"]:
        changes += 1
        if current["begin"] < previous["end"]:
            overlapping += 1
report("Speaker changes between consecutive utterances: " + str(changes))
report("  of which the next speaker begins before the previous utterance has ended: " + str(overlapping)
       + " (" + str(round(100 * overlapping / changes)) + "%)")
report()

# checks
report("7. CHECKS")
if changed_labels:
    report("Dialogue act labels that were respelled: " + ", ".join(repr(l) for l in sorted(changed_labels)))
if problems:
    for p in problems:
        report("PROBLEM: " + p)
else:
    report("No problems found.")

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\nReport saved to " + OUTPUT_PATH)