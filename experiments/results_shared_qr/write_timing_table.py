"""Emit LaTeX Table 3 (moment_runtime.tex) and the Supplementary Table S2
environment (scaled_block_table.tex) from outputs/summary.json.

Since manuscript v9 both tables use a two-level header with one column block
per cohort (or array size) instead of the earlier ``primary/confirmation``
slash cells.  Every numeric cell is read from outputs/summary.json; nothing
is transcribed by hand.
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("CM1", "CM2", "TR-Fast", "TR-Shared", "TR-Block")
SIZES = ("M16_K3_N64", "M32_K4_N128")

TABLE3_CAPTION = (
    r"\caption{Online delivery at $(\gamma,\rho)=(0.5,0.30)$ on the primary and confirmation cohorts "
    r"($100$ pools and seven timed calls per pool, $700$ calls per cohort). Pool rows report the number of "
    r"pools whose seven-run median decision time meets the cold or warm budget; rows marked ``all seven "
    r"runs'' require every run to meet the budget. Only pools with a certified candidate can be delivered "
    r"(last row). The per-call row counts individual calls meeting $0.5$~ms out of the $700$ calls per "
    r"cohort; calls in pools without a certified candidate are never delivered.}"
)

TABLE_S2_CAPTION = (
    r"\caption{Five-method cold and warm delivery on the enlarged two-cell RIS" "\n"
    r"codebooks of sizes $(M,K,N)=(16,3,64)$ and $(32,4,128)$ (seeds 8501--8524," "\n"
    r"$24$ pools and $24$ candidates per pool and size). Entries are pool counts" "\n"
    r"out of $24$ whose seven-run median decision time meets the budget (the" "\n"
    r"``all seven runs'' row requires every run to meet the budget), restricted to" "\n"
    r"pools with a certified candidate; P95 rows report the 95th percentile of the" "\n"
    r"pool medians in milliseconds.}"
)

ROWS3 = [
    ("Cold $0.25$~ms", lambda d: d["cold_median_counts"]["0.25"]),
    ("Cold $0.5$~ms", lambda d: d["cold_median_counts"]["0.5"]),
    ("Cold $0.5$~ms, all seven runs", lambda d: d["cold_all_seven_counts"]["0.5"]),
    ("Cold $0.5$~ms, per call", lambda d: d["cold_per_call_counts"]["0.5"]),
    ("Cold $1$~ms", lambda d: d["cold_median_counts"]["1.0"]),
    ("Cold $1$~ms, all seven runs", lambda d: d["cold_all_seven_counts"]["1.0"]),
    ("Cold $2$~ms", lambda d: d["cold_median_counts"]["2.0"]),
    ("Cold $4$~ms", lambda d: d["cold_median_counts"]["4.0"]),
    ("Warm $0.25$~ms", lambda d: d["warm_median_count"]),
    ("No deadline", lambda d: d["available_pools"]),
]


def table3(summary):
    primary = summary["two_cell"]["primary"]["0.5/0.30"]["methods"]
    confirmation = summary["two_cell"]["confirmation"]["0.5/0.30"]["methods"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        TABLE3_CAPTION,
        r"\label{tab:moment-timing}",
        r"\begin{tabular}{@{}lrrrrr@{\hspace{8pt}}rrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Primary cohort} & \multicolumn{5}{c}{Confirmation cohort}\\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        r"Budget criterion & CM1 & CM2 & TR-Fast & TR-Shared & TR-Block & CM1 & CM2 & TR-Fast & TR-Shared & TR-Block\\",
        r"\midrule",
    ]
    for label, fn in ROWS3:
        cells = [fn(primary[m]) for m in METHODS] + [fn(confirmation[m]) for m in METHODS]
        lines.append(label + " & " + " & ".join(str(int(v)) for v in cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def table_s2(summary):
    scaled = summary["scaled"]

    def cells(gate, fn):
        first = [fn(scaled[SIZES[0]][gate]["methods"][m]) for m in METHODS]
        second = [fn(scaled[SIZES[1]][gate]["methods"][m]) for m in METHODS]
        return [str(v) for v in first + second]

    def med(key):
        return lambda d: int(d["cold_median_counts"][key])

    def all7(key):
        return lambda d: int(d["cold_all_seven_counts"][key])

    def pct(key):
        return lambda d: f"{d[key]:.3f}"

    body = [
        r"$(1,0.30)$ & Cold $0.5$~ms & " + " & ".join(cells("1/0.30", med("0.5"))) + r"\\",
        r" & Cold $1$~ms & " + " & ".join(cells("1/0.30", med("1.0"))) + r"\\",
        r" & Cold $2$~ms & " + " & ".join(cells("1/0.30", med("2.0"))) + r"\\",
        r" & No deadline & " + " & ".join(cells("1/0.30", lambda d: int(d["available_pools"]))) + r"\\",
        r"\midrule",
        r"$(2,0.20)$ & Cold $1$~ms & " + " & ".join(cells("2/0.20", med("1.0"))) + r"\\",
        r" & Cold $2$~ms & " + " & ".join(cells("2/0.20", med("2.0"))) + r"\\",
        r" & Cold $2$~ms, all seven runs & " + " & ".join(cells("2/0.20", all7("2.0"))) + r"\\",
        r" & Warm $0.25$~ms & " + " & ".join(cells("2/0.20", lambda d: int(d["warm_median_count"]))) + r"\\",
        r" & No deadline & " + " & ".join(cells("2/0.20", lambda d: int(d["available_pools"]))) + r"\\",
        r" & Cold P95 (ms) & " + " & ".join(cells("2/0.20", pct("cold_p95_ms"))) + r"\\",
        r" & Warm P95 (ms) & " + " & ".join(cells("2/0.20", pct("warm_p95_ms"))) + r"\\",
        r"\midrule",
        r"$(4,0.10)$ & Cold $2$~ms & " + " & ".join(cells("4/0.10", med("2.0"))) + r"\\",
        r" & No deadline & " + " & ".join(cells("4/0.10", lambda d: int(d["available_pools"]))) + r"\\",
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        TABLE_S2_CAPTION,
        r"\label{tab:scaled-block}",
        r"\begin{tabular}{@{}llrrrrr@{\hspace{6pt}}rrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{5}{c}{$(16,3,64)$} & \multicolumn{5}{c}{$(32,4,128)$}\\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
        r"$(\gamma,\rho)$ & Metric & CM1 & CM2 & TR-Fast & TR-Shared & TR-Block & CM1 & CM2 & TR-Fast & TR-Shared & TR-Block\\",
        r"\midrule",
    ] + body + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=HERE / "outputs" / "summary.json")
    parser.add_argument("--out", type=Path, required=True, help="main-text Table 3 (moment_runtime.tex)")
    parser.add_argument("--out-s2", type=Path, default=None,
                        help="supplementary Table S2 environment (default: <out dir>/scaled_block_table.tex)")
    args = parser.parse_args()
    out_s2 = args.out_s2 or (args.out.parent / "scaled_block_table.tex")

    s = json.loads(args.summary.read_text(encoding="utf-8"))
    for path, text in ((args.out, table3(s)), (out_s2, table_s2(s))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(f"Wrote {args.out} and {out_s2}")


if __name__ == "__main__":
    main()
