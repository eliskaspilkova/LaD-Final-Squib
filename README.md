# Repair and partner uptake in a co-constructed memory ("Bowling Story")

Final squib for Language as Data 2026. Corpus: a 3-minute conversation between Ella and Eddie (64 utterances), annotated in ELAN for dialogue acts and repair.

**Research question:** After a speaker's turn that contains a self-repair, does the partner take up the turn more often, and more quickly, than after a turn without repair?

## Repository contents

| Path | Content |
|---|---|
| `squib.pdf` | The squib, with the annotation guidelines in Appendix A and corpus statistics in Appendix B |
| `data/fullannotation.eaf` | Final ELAN file with audio, metadata, transcription, independent annotator tiers and gold tiers |
| `data/gold_adjudication.xlsx` | Independent labels of both annotators, the adjudicated gold labels and the reason for each decision |
| `data/da_all_annotators.csv`, `data/repair_all_annotators.csv` | Labels of annotator 1 (h1), annotator 2 (h2) and the language model (llm), per utterance |
| `data/turns_uptake.csv` | Turn-level table used for the tests (repair turn, uptake, signed gap) |
| `code/Linguisticphenomenaanalysis.py` | Builds the turn table and runs Fisher's exact test (H1a, H1b) and Mann-Whitney U (H1c) |
| `code/LinguisticAnalysismine.py`, `code/LinguisticAnalysispartner.py` | Descriptive statistics of the corpus for each annotator (Appendix B) |
| `code/llm_annotate.py` | Runs the local language model on the utterances and logs Cohen's kappa |
| `prompts/` | Prompt log: `da_v1-3.txt`, `repair_v1-3.txt` |
| `runs/` | Output CSVs of all model runs and `log.csv` |

## How to run

```
pip install openpyxl scipy numpy pandas scikit-learn
```

1. **Tests.** Open `code/Linguisticphenomenaanalysis.py`, set `ELAN_EXPORT` (tab-delimited ELAN export with the `Speaker 1` / `Speaker 2` transcription tiers) and `GOLD_XLSX` (`data/gold_adjudication.xlsx`), then run it. It prints the test results and writes `turns_uptake.csv`.
2. **Corpus statistics.** Set the paths at the top of the two `LinguisticAnalysis*.py` scripts and run them with the tab-delimited export of each annotator.
3. **Language model.** `llm_annotate.py` expects a local OpenAI-compatible server at `http://localhost:8080` (Llama 3 8B, Q4_K_M). Example:
   `python llm_annotate.py --task repair --prompt prompts/repair_v3.txt --temp 0.8 --seed 1`
   The final runs used `da_v3.txt` at temperature 0.2 and `repair_v3.txt` at temperature 0.8, with seeds 1, 2 and 3. The kappa printed by the script is computed against the file passed with `--gold`, which contains adjudicated labels; the reliability values in the squib use the independent labels of each annotator (columns h1 and h2 in the CSV files).

## Annotation procedure

- Both annotators labelled all utterances independently, apart from the first ten pilot utterances, which were labelled together.
- Agreed labels are gold automatically. All disagreements (33 dialogue act, 13 repair) were adjudicated by one annotator (the author), based on the guidelines and the transcript only. The reasons are in `data/gold_adjudication.xlsx`.
- The reliability values (Cohen's kappa) are based on the independent labels, not the gold labels.

## Main results (gold labels, 43 turns with a following turn)

| Hypothesis | Result |
|---|---|
| H1a: more uptake after repair turns | 9 of 16 vs 9 of 27, Fisher's exact test p = .125 |
| H1b: more uptake after SEARCHING | 6 of 7 vs 3 of 9, p = .055 |
| H1c: shorter gap after repair turns | median 0.16 s vs 0.20 s, Mann-Whitney U = 238, p = .71 |

The results are exploratory (one conversation, 43 turns). See the squib for the limitations.

## AI use and collaboration

The annotation was done in ELAN by the author and a partner. Claude (Anthropic) was used for planning, for drafting and checking the analysis scripts and LaTeX text, and to propose a first version of the gold-label decisions, which the author reviewed and changed. A local Llama model was used as an annotator in the prompt experiment. The author is responsible for all content.
