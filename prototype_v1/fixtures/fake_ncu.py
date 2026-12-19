"""Export metric rows from a known fake report for CPU validation."""

from pathlib import Path
import sys


def main():
    operation, report, csv, page, details = sys.argv[1:]
    assert (operation, csv, page, details) == ("--import", "--csv", "--page", "details")
    assert Path(report).read_text(encoding="utf-8").strip() == "CPU fixture profile report"
    print('"Kernel Name","Metric Name","Metric Unit","Metric Value"')
    print('"fixture_kernel","gpu__time_duration.sum","usecond","11.00"')


if __name__ == "__main__":
    main()
