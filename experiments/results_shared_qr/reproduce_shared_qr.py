"""Reaggregate stored shared-QR and block-TR timing records and regenerate Fig. 2 and Table 3."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    out = HERE / "outputs"
    subprocess.run([sys.executable, str(HERE / "shared_qr_summarize.py"), "--in-dir", str(out)], check=True)
    subprocess.run([
        sys.executable, str(HERE / "plot_shared_qr_deadlines.py"),
        "--csv", str(out / "shared_qr_cold_delivery.csv"),
        "--out", str(out / "shared_qr_deadlines"),
    ], check=True)
    subprocess.run([
        sys.executable, str(HERE / "write_timing_table.py"),
        "--summary", str(out / "summary.json"),
        "--out", str(out / "moment_runtime.tex"),
        "--out-s2", str(out / "scaled_block_table.tex"),
    ], check=True)
    print("Regenerated summary.json, shared_qr_deadlines.pdf, moment_runtime.tex, and scaled_block_table.tex")


if __name__ == "__main__":
    main()
