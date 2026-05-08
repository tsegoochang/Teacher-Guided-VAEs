import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAPER_OUT = RESULTS / "paper"
PAPER_OUT.mkdir(parents=True, exist_ok=True)

# Historical/full-run locations plus smoke-test locations.
# Missing summaries are skipped, so this script is safe to run after smoke tests.
RUNS = {
    "cifar10_full": RESULTS / "cifar10_full" / "summary.json",
    "cifar10_noalign": RESULTS / "cifar10_noalign" / "summary.json",
    "cifar10_nolate": RESULTS / "cifar10_nolate" / "summary.json",
    "smoke_full": RESULTS / "smoke_cifar10_2epochs" / "full" / "summary.json",
    "smoke_noalign": RESULTS / "smoke_cifar10_2epochs" / "noalign" / "summary.json",
    "smoke_rescue": RESULTS / "smoke_cifar10_2epochs" / "rescue_from_noalign" / "summary.json",
}


def load_summary(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_float(summary, key, default=float("nan")):
    value = summary.get(key, default)
    try:
        return float(value)
    except Exception:
        return default


def build_tables():
    rows = []
    for name, path in RUNS.items():
        if not path.exists():
            continue
        s = load_summary(path)
        rows.append(
            (
                name,
                get_float(s, "linear_probe"),
                get_float(s, "final_psnr"),
                get_float(s, "final_align"),
                get_float(s, "teacher_I"),
                get_float(s, "final_margin"),
                get_float(s, "final_student_mi"),
            )
        )

    tex = ["% auto-generated table rows"]
    for r in rows:
        tex.append(
            f"{r[0]} & {r[1]:.4f} & {r[2]:.4f} & {r[3]:.4f} & "
            f"{r[4]:.4f} & {r[5]:.4f} & {r[6]:.4f} \\\\"
        )
    (PAPER_OUT / "generated_rows.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def plot_summary():
    names, probes, margins, psnrs, smis = [], [], [], [], []
    for name, path in RUNS.items():
        if not path.exists():
            continue
        s = load_summary(path)
        names.append(name)
        probes.append(get_float(s, "linear_probe"))
        margins.append(get_float(s, "final_margin"))
        psnrs.append(get_float(s, "final_psnr"))
        smis.append(get_float(s, "final_student_mi"))

    if not names:
        print(f"No CIFAR-10 summaries found under {RESULTS}; wrote empty table only.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].bar(range(len(names)), margins)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    axes[0].set_title("Theorem margins")

    axes[1].scatter(margins, probes)
    for n, m, p in zip(names, margins, probes):
        axes[1].annotate(n, (m, p), fontsize=8)
    axes[1].set_xlabel("margin")
    axes[1].set_ylabel("linear probe")
    axes[1].set_title("Margin vs probe")

    axes[2].scatter(margins, smis)
    for n, m, s in zip(names, margins, smis):
        axes[2].annotate(n, (m, s), fontsize=8)
    axes[2].set_xlabel("margin")
    axes[2].set_ylabel("student MI")
    axes[2].set_title("Margin vs student MI")

    fig.tight_layout()
    fig.savefig(PAPER_OUT / "paper_summary.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    build_tables()
    plot_summary()
    print("Saved assets to", PAPER_OUT)
