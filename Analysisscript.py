# Inter-annotator agreement and error analysis for Human 1, Human 2, and LLM.

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import cohen_kappa_score, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent

DA_ORIGINAL = BASE_DIR / "A3dialogueactsoriginal.txt"
DA_PARTNER = BASE_DIR / "A3dialogueactspartner.txt"
DA_LLM_CSV = BASE_DIR / "da_da_v3_t0.2_s1_093145.csv"

REP_ORIGINAL = BASE_DIR / "A3Repairoriginal.txt"
REP_PARTNER = BASE_DIR / "A3Repairpartner.txt"
REP_LLM_CSV = BASE_DIR / "repair_repair_v3_t0.8_s1_095512.csv"

OUT = BASE_DIR

DA_LABELS = [
    "STATEMENT",
    "OTHER",
    "ACKNOWLEDGEMENT",
    "QUESTION",
    "DIRECTIVE",
    "EXPRESSIVE",
    "REPAIR",
    "ANSWER",
    "APOLOGY",
    "GREETING",
    "GOODBYE",
    "MISSING",
]

REP_LABELS = [
    "X",
    "SEARCHING",
    "REPLACEMENT",
    "REPETITION",
    "MARKING",
    "INVALID",
]

DA_MAP = {
    "STATEMENT": "STATEMENT",
    "OTHER": "OTHER",
    "ACKNOWLEDGEMENT": "ACKNOWLEDGEMENT",
    "ACKNOWLEDGEMENTBACKCHANNEL": "ACKNOWLEDGEMENT",
    "ACKNOWLEDGEMENT/BACKCHANNEL": "ACKNOWLEDGEMENT",
    "REPAIR": "REPAIR",
    "REPAIR/CLARIFICATION": "REPAIR",
    "REPAIRCLARIFICATION": "REPAIR",
    "DIRECTIVE": "DIRECTIVE",
    "DIRECTIVE/REQUEST": "DIRECTIVE",
    "DIRECTIVEREQUEST": "DIRECTIVE",
    "ANSWER": "ANSWER",
    "EXPRESSIVE": "EXPRESSIVE",
    "EXPRESSIVE/EMOTIVE": "EXPRESSIVE",
    "EXPRESSIVEEMOTIVE": "EXPRESSIVE",
    "QUESTION": "QUESTION",
    "APOLOGY": "APOLOGY",
    "GREETING": "GREETING",
    "GOODBYE": "GOODBYE",
    "": "MISSING",
    "MISSING": "MISSING",
    "INVALID": "INVALID",
}


def ts_to_seconds(ts: str) -> float:
    """Convert HH:MM:SS.mmm timestamp string to float seconds."""
    h, m, s = ts.split(":")
    return round(int(h) * 3600 + int(m) * 60 + float(s), 3)


def normalise_da(raw: str) -> str:
    """Normalise dialogue act labels across ELAN exports and LLM CSV outputs."""
    cleaned = re.sub(r"\s*/\s*", "/", str(raw).strip().upper())
    if cleaned in DA_MAP:
        return DA_MAP[cleaned]
    raise ValueError(f"Unknown dialogue act label: {raw!r}")


def normalise_repair(raw: str) -> str:
    """Normalise repair annotation labels to the 5-category scheme + INVALID."""
    cleaned = str(raw).strip().upper()
    if cleaned in REP_LABELS:
        return cleaned
    if cleaned in ("", "EMPTY", "NONE", "NO LABEL"):
        return "X"
    raise ValueError(f"Unknown repair label: {raw!r}")


def parse_tsv_annotations(path: Path, tier_pattern: re.Pattern, default_missing: str) -> pd.DataFrame:
    """Parse tab-separated ELAN exports with tier, speaker, timestamps, and annotation columns."""
    rows = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith('"#file') or line.startswith("Speaker "):
            continue

        parts = raw_line.split("\t")
        tier_name = parts[0].strip()
        match = tier_pattern.match(tier_name)
        if not match:
            continue

        speaker = match.group(1).capitalize()
        start_ts = parts[2].strip() if len(parts) > 2 else ""
        end_ts = parts[6].strip() if len(parts) > 6 else ""
        raw_label = parts[-1].strip() if len(parts) > 1 else ""

        rows.append({
            "tier": tier_name,
            "speaker": speaker,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "start": ts_to_seconds(start_ts) if start_ts else np.nan,
            "raw_label": raw_label if raw_label else default_missing,
        })
    return pd.DataFrame(rows)


def align_by_speaker_start(llm_df: pd.DataFrame, h_df: pd.DataFrame, fallback: str, tol: float = 0.05) -> list[str]:
    """Align human ELAN rows to LLM CSV rows by speaker and closest start time."""
    h_copy = h_df.copy()
    h_copy["used"] = False
    aligned = []

    for _, row in llm_df.iterrows():
        spk = str(row["speaker"]).strip().capitalize()
        t = float(row["start"])
        candidates = h_copy[(~h_copy["used"]) & (h_copy["speaker"] == spk)]
        if len(candidates) > 0:
            diffs = (candidates["start"] - t).abs()
            best_idx = diffs.idxmin()
            if diffs.loc[best_idx] <= tol:
                aligned.append(h_copy.loc[best_idx, "label"])
                h_copy.loc[best_idx, "used"] = True
                continue
        aligned.append(fallback)

    return aligned


def band(k: float) -> str:
    """Landis & Koch style agreement band."""
    if np.isnan(k) or k < 0:
        return "poor"
    for limit, name in [
        (0.20, "slight"),
        (0.40, "fair"),
        (0.60, "moderate"),
        (0.80, "substantial"),
    ]:
        if k <= limit:
            return name
    return "almost perfect"


def kappa_ipf(matrix: np.ndarray, max_iter: int = 1000, tol: float = 1e-12) -> float:
    """Compute Holle & Rein's modified kappa via Iterative Proportional Fitting."""
    m = matrix.astype(float)
    total = m.sum()
    if total == 0:
        return float("nan")
    p_o = np.trace(m) / total

    row_margin = m.sum(axis=1)
    col_margin = m.sum(axis=0)
    expected = np.outer(row_margin, col_margin) / total

    target_r = np.full(m.shape[0], total / m.shape[0])
    target_c = np.full(m.shape[1], total / m.shape[1])
    est = expected.copy()
    for _ in range(max_iter):
        prev = est.copy()
        r_sum = est.sum(axis=1, keepdims=True)
        est = np.where(r_sum > 0, est * (target_r[:, None] / np.where(r_sum > 0, r_sum, 1.0)), 0.0)
        c_sum = est.sum(axis=0, keepdims=True)
        est = np.where(c_sum > 0, est * (target_c[None, :] / np.where(c_sum > 0, c_sum, 1.0)), 0.0)
        if np.max(np.abs(est - prev)) < tol:
            break

    p_e = np.trace(est) / total
    if p_e >= 1.0:
        return 0.0
    return max(0.0, float((p_o - p_e) / (1.0 - p_e)))


def holle_rein_marginal_kappa(a: pd.Series, b: pd.Series, labels: list[str]) -> float:
    """Compute Holle & Rein (2015) nominal modified kappa using pooled category marginals."""
    if len(a) == 0:
        return float("nan")
    p_o = float((a == b).mean())
    p_e = sum((((a == c).mean() + (b == c).mean()) / 2.0) ** 2 for c in labels)
    if p_e >= 1.0:
        return 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def evaluate_task(
    df: pd.DataFrame,
    task_name: str,
    labels: list[str],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute pairwise metrics, confusion matrices, category summaries, and mismatch logs."""
    pairs = [
        ("Human 1 vs Human 2", "h1", "h2", "Human 1", "Human 2"),
        ("Human 1 vs LLM", "h1", "llm", "Human 1", "LLM"),
        ("Human 2 vs LLM", "h2", "llm", "Human 2", "LLM"),
    ]

    summary_rows = []
    per_label_rows = []
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9ec5f4", "#2a78d6", "#0d366b"])

    for pair_title, col_a, col_b, name_a, name_b in pairs:
        a = df[col_a]
        b = df[col_b]
        active = [c for c in labels if ((a == c).sum() + (b == c).sum()) > 0]
        m = confusion_matrix(a, b, labels=active)

        raw_agr = float((a == b).mean())
        std_k = float(cohen_kappa_score(a, b))
        hr_k = holle_rein_marginal_kappa(a, b, active)
        ipf_k = kappa_ipf(m)

        summary_rows.append({
            "task": task_name,
            "pair": pair_title,
            "n": len(df),
            "matches": int((a == b).sum()),
            "mismatches": int((a != b).sum()),
            "raw_agreement": round(raw_agr, 4),
            "cohen_kappa": round(std_k, 4),
            "holle_rein_kappa": round(hr_k, 4),
            "kappa_ipf": round(ipf_k, 4),
            "band": band(std_k),
        })

        slug = f"{task_name.lower().replace(' ', '_')}_{col_a}_vs_{col_b}"
        pd.DataFrame(m, index=active, columns=active).to_csv(out_dir / f"matrix_{slug}.csv")

        fig, ax = plt.subplots(figsize=(7.2, 6.2))
        ax.imshow(m, cmap=cmap, vmin=0)
        for i in range(len(active)):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="#52514e"))
            for j in range(len(active)):
                if m[i, j]:
                    ax.text(
                        j,
                        i,
                        m[i, j],
                        ha="center",
                        va="center",
                        color="white" if m[i, j] > m.max() * 0.45 else "black",
                    )
        ax.set_xticks(range(len(active)), active, rotation=45, ha="right")
        ax.set_yticks(range(len(active)), active)
        ax.set_xlabel(f"{name_b} label")
        ax.set_ylabel(f"{name_a} label")
        ax.set_title(f"{task_name} ({pair_title})\nRaw={raw_agr*100:.1f}%, Cohen κ={std_k:.3f}, H&R κ={hr_k:.3f}")
        fig.tight_layout()
        fig.savefig(out_dir / f"matrix_{slug}.png", dpi=180)
        plt.close(fig)

        for lbl in labels:
            na = int((a == lbl).sum())
            nb = int((b == lbl).sum())
            nm = int(((a == lbl) & (b == lbl)).sum())
            nu = int(((a == lbl) | (b == lbl)).sum())
            if nu > 0:
                per_label_rows.append({
                    "task": task_name,
                    "pair": pair_title,
                    "label": lbl,
                    "count_a": na,
                    "count_b": nb,
                    "matches": nm,
                    "union": nu,
                    "jaccard_agreement": round(nm / nu, 4),
                    "specific_agreement": round(2 * nm / (na + nb), 4),
                })

    mismatches = df[(df["h1"] != df["llm"]) | (df["h2"] != df["llm"]) | (df["h1"] != df["h2"])].copy()
    return pd.DataFrame(summary_rows), pd.DataFrame(per_label_rows), mismatches


def plot_summary_bars(da_sum: pd.DataFrame, rep_sum: pd.DataFrame, out_dir: Path) -> None:
    """Plot pairwise raw agreement, Cohen's kappa, and Holle & Rein's kappa for both tasks."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, sub, title in [
        (axes[0], da_sum, "Dialogue Acts (n=64, v3 @ t=0.2)"),
        (axes[1], rep_sum, "Repair Strategies (n=64, v3 @ t=0.8)"),
    ]:
        x = np.arange(len(sub))
        w = 0.25
        ax.bar(x - w, sub["raw_agreement"] * 100, width=w, color="#2a78d6", label="Raw Agreement (%)")
        ax.bar(x, sub["cohen_kappa"] * 100, width=w, color="#eb6834", label="Cohen's κ (×100)")
        ax.bar(x + w, sub["holle_rein_kappa"] * 100, width=w, color="#2e9e66", label="Holle & Rein's κ (×100)")
        ax.set_xticks(x, ["Human 1 vs\nHuman 2", "Human 1 vs\nLLM", "Human 2 vs\nLLM"])
        ax.set_ylim(0, 100)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        for i in range(len(sub)):
            ax.text(i - w, sub["raw_agreement"].iloc[i] * 100 + 1.5, f"{sub['raw_agreement'].iloc[i]*100:.1f}%", ha="center", fontsize=7.5)
            ax.text(i, sub["cohen_kappa"].iloc[i] * 100 + 1.5, f"{sub['cohen_kappa'].iloc[i]:.3f}", ha="center", fontsize=7.5)
            ax.text(i + w, sub["holle_rein_kappa"].iloc[i] * 100 + 1.5, f"{sub['holle_rein_kappa'].iloc[i]:.3f}", ha="center", fontsize=7.5)
    axes[0].set_ylabel("Percentage / Kappa × 100")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "step4_pairwise_agreement.png", dpi=180)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    da_h1 = parse_tsv_annotations(
        DA_ORIGINAL,
        re.compile(r"^(Eddie|Ella)\s+Dialogue Act Annotation Labels\b", re.IGNORECASE),
        default_missing="MISSING",
    )
    da_h2 = parse_tsv_annotations(
        DA_PARTNER,
        re.compile(r"^(Eddie|Ella)\s+Dialogue Act Annotation Labels\b", re.IGNORECASE),
        default_missing="MISSING",
    )
    da_h1["label"] = da_h1["raw_label"].map(normalise_da)
    da_h2["label"] = da_h2["raw_label"].map(normalise_da)

    da_llm = pd.read_csv(DA_LLM_CSV)
    da_llm["start"] = da_llm["start"].round(3)
    da_llm["llm_norm"] = da_llm["llm"].map(normalise_da)

    da_merged = pd.DataFrame({
        "id": da_llm["id"],
        "speaker": da_llm["speaker"],
        "start": da_llm["start"],
        "text": da_llm["text"],
        "h1": align_by_speaker_start(da_llm, da_h1, "MISSING"),
        "h2": align_by_speaker_start(da_llm, da_h2, "MISSING"),
        "llm": da_llm["llm_norm"].values,
    })
    da_merged.to_csv(OUT / "da_all_annotators.csv", index=False)

    rep_h1 = parse_tsv_annotations(
        REP_ORIGINAL,
        re.compile(r"^(Eddie|Ella)\s+Repair Annotation\b", re.IGNORECASE),
        default_missing="X",
    )
    rep_h2 = parse_tsv_annotations(
        REP_PARTNER,
        re.compile(r"^(Eddie|Ella)\s+Repair Annotation\b", re.IGNORECASE),
        default_missing="X",
    )
    rep_h1["label"] = rep_h1["raw_label"].map(normalise_repair)
    rep_h2["label"] = rep_h2["raw_label"].map(normalise_repair)

    rep_llm = pd.read_csv(REP_LLM_CSV)
    rep_llm["start"] = rep_llm["start"].round(3)
    rep_llm["llm_norm"] = rep_llm["llm"].map(normalise_repair)

    rep_merged = pd.DataFrame({
        "id": rep_llm["id"],
        "speaker": rep_llm["speaker"],
        "start": rep_llm["start"],
        "text": rep_llm["text"],
        "h1": align_by_speaker_start(rep_llm, rep_h1, "X"),
        "h2": align_by_speaker_start(rep_llm, rep_h2, "X"),
        "llm": rep_llm["llm_norm"].values,
    })
    rep_merged.to_csv(OUT / "repair_all_annotators.csv", index=False)

    da_sum, da_lbl, da_mis = evaluate_task(da_merged, "Dialogue Acts", DA_LABELS, OUT)
    rep_sum, rep_lbl, rep_mis = evaluate_task(rep_merged, "Repair", REP_LABELS, OUT)

    all_sum = pd.concat([da_sum, rep_sum], ignore_index=True)
    all_lbl = pd.concat([da_lbl, rep_lbl], ignore_index=True)

    all_sum.to_csv(OUT / "step4_summary.csv", index=False)
    all_lbl.to_csv(OUT / "step4_per_label.csv", index=False)
    da_mis.to_csv(OUT / "step4_da_mismatches.csv", index=False)
    rep_mis.to_csv(OUT / "step4_repair_mismatches.csv", index=False)

    plot_summary_bars(da_sum, rep_sum, OUT)

    for table in (all_sum, all_lbl, da_mis, rep_mis):
        print("\n" + table.to_string(index=False))


if __name__ == "__main__":
    main()
    