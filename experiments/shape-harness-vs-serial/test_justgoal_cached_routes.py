"""Check that the native adapters use the exact standalone strict cache settings."""

import json
from pathlib import Path
import unittest

from justgoal_cached_routes import strict_evaluator_args, strict_runtime_files


STUDY = Path(__file__).parent


class CachedRoutesTest(unittest.TestCase):
    def test_native_routes_match_strict_plans(self):
        plans = {
            "gdn_fwd": "prepared-gdn-strict-cached",
            "dsa_decode_fwd": "prepared-justgoal-strict-cached",
            "moe_fp8_fwd": "prepared-justgoal-strict-cached",
        }
        for task, plan in plans.items():
            with self.subTest(task=task):
                path = STUDY / plan / "configs" / f"{task}-serial-r1.json"
                evaluator = json.loads(path.read_text(encoding="utf-8"))["evaluator"]
                command = evaluator["command"]
                filename, args = strict_evaluator_args(task, "{phase}")
                self.assertEqual(filename, Path(command[1]).name)
                self.assertEqual(list(args), command[command.index("--cache-root"):])
                self.assertFalse(evaluator.get("reuse_successful_search", False))
                for phase in ("search", "final"):
                    self.assertIn(phase, strict_evaluator_args(task, phase)[1])

    def test_pinned_dependency_files_exist(self):
        files = strict_runtime_files()
        self.assertEqual(len(files), len(set(files)))
        self.assertIn("justgoal_cached_routes.py", files)
        for name in files:
            self.assertTrue((STUDY / name).is_file(), name)

    def test_smoke_uses_a_separate_route(self):
        with self.assertRaisesRegex(ValueError, "phase"):
            strict_evaluator_args("gdn_fwd", "smoke")


if __name__ == "__main__":
    unittest.main()
