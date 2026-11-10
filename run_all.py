"""Run the whole project in order. Use --skip-download to reuse data already on disk."""
from __future__ import annotations

import argparse
import subprocess
import sys

DOWNLOADS = ["src.data.announcements", "src.data.download_prices"]
STEPS = ["src.analysis.baseline", "src.analysis.event_study", "src.analysis.forecast", "src.analysis.ppm",
         "src.analysis.further_tests", "src.analysis.exploratory", "src.analysis.ibkr_check", "src.analysis.out_of_sample", "src.analysis.ibkr_early", "src.analysis.later_tests", "src.analysis.review_checks", "src.report.make_tables", "src.report.make_figures", "src.report.build_report"]


def main() -> None:
    """Run every step in order, stopping at the first failure. The slow tick download is run separately."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-download", action="store_true")
    args = p.parse_args()
    for module in ([] if args.skip_download else DOWNLOADS) + STEPS:
        print(f"\n=== {module}", flush=True)
        subprocess.run([sys.executable, "-m", module], check=True)


if __name__ == "__main__":
    main()
