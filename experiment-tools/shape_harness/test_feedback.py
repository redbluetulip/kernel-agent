import csv
import io
from pathlib import Path
import tempfile
import unittest

from .feedback import public_profile_csv


class ProfileFeedbackTests(unittest.TestCase):
    def test_short_metric_rows_keep_original_values_and_units(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.csv"
            path.write_text(
                'Process ID,Process Name,Host Name,Kernel Name,Metric Name,Metric Unit,Metric Value,Rule Name,Rule Type\n'
                '42,python,host,k,Duration,us,"1,234.5600",\n'
                '42,python,host,k,Count,,0\n'
                '42,python,host,k,,,,Rule Name,Warning\n',
                encoding="utf-8-sig",
            )
            rows = list(csv.reader(io.StringIO(public_profile_csv(path).decode("utf-8"))))
            self.assertEqual(rows, [
                ["Kernel Name", "Metric Name", "Metric Unit", "Metric Value", "Rule Name", "Rule Type"],
                ["k", "Duration", "us", "1,234.5600", "", ""],
                ["k", "Count", "", "0", "", ""],
                ["k", "", "", "", "Rule Name", "Warning"],
            ])

    def test_report_without_metric_rows_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.csv"
            header = "Kernel Name,Metric Name,Metric Unit,Metric Value,Rule Name\n"
            for body in ("", "k,Duration\n", "k,Duration,us, ,Rule Name\n"):
                with self.subTest(body=body):
                    path.write_text(header + body, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "NCU CSV has no metric rows"):
                        public_profile_csv(path)

    def test_csv_parse_failure_is_a_value_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.csv"
            path.write_text("Kernel Name,Metric Name,Metric Unit,Metric Value\nk,Duration,us,"
                            + "0" * (csv.field_size_limit() + 1), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid NCU CSV data"):
                public_profile_csv(path)
