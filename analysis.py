"""Statistical analysis, bootstrap CIs, and LaTeX table export for CompactLM."""

from __future__ import annotations

import argparse
import json
import random
from typing import Any


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) at 95% via percentile bootstrap."""
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    mean = sum(values) / n
    low = means[int(0.025 * n_boot)]
    high = means[int(0.975 * n_boot)]
    return round(mean, 4), round(low, 4), round(high, 4)


def to_latex_ablation_table(report: dict[str, Any]) -> str:
    """Convert an eval_suite.py offline report into a LaTeX booktabs table."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Task & Raw & Verbose DSL & Compact DSL & Savings (\%) \\",
        r"\midrule",
    ]
    for row in report.get("tasks", []):
        name = row["task"].replace("_", r"\_")
        lines.append(
            f"{name} & {row['raw_instr_tokens']} & {row['dsl_verbose_tokens']} "
            f"& {row['dsl_compact_tokens']} & {row['compact_instr_savings_pct']:.1f}\\% \\\\"
        )
    s = report.get("summary", {})
    lines.extend([
        r"\midrule",
        f"\\textbf{{Average}} & — & — & — & \\textbf{{{s.get('avg_instruction_savings_pct', 0.0):.1f}\\%}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Exact \texttt{tiktoken} instruction token counts across tasks.}",
        r"\label{tab:ablation}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze CompactLM eval JSON and export LaTeX tables")
    ap.add_argument("input_json", help="Path to JSON output from eval_suite.py")
    ap.add_argument("--latex", action="store_true", help="Print LaTeX table")
    args = ap.parse_args()

    with open(args.input_json, "r", encoding="utf-8") as f:
        report = json.load(f)

    if report.get("mode") == "offline":
        savings = [r["compact_instr_savings_pct"] for r in report.get("tasks", [])]
        mean, lo, hi = bootstrap_ci(savings)
        print(f"Instruction savings (%): mean={mean} (95% CI: [{lo}, {hi}])")
        if args.latex:
            print()
            print(to_latex_ablation_table(report))
    else:
        results = report.get("results", [])
        for cond in ("raw", "extractive_baseline", "compactlang"):
            vals = [r[cond] for r in results if cond in r]
            if not vals:
                continue
            in_tok = [v["input_tokens"] for v in vals]
            out_tok = [v["output_tokens"] for v in vals]
            qual = [v["quality_score"] for v in vals]
            fmt_rate = sum(1 for v in vals if v.get("format_valid")) / len(vals)
            print(
                f"{cond:20s} | in_tok={bootstrap_ci(in_tok)} | out_tok={bootstrap_ci(out_tok)} "
                f"| quality={bootstrap_ci(qual)} | format_valid={fmt_rate:.0%}"
            )


if __name__ == "__main__":
    main()
