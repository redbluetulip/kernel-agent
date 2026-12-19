import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .storage import atomic_json, bundle_hash, read_json, snapshot, verified_copy


class StorageTests(unittest.TestCase):
    def test_atomic_write_retries_sharing_failure_without_truncating_old_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            atomic_json(path, {"version": "old"})
            real_replace = os.replace
            calls = []
            def racing_reader(source, target):
                calls.append((source, target))
                if len(calls) <= 2:
                    self.assertEqual(read_json(path), {"version": "old"})
                    raise PermissionError("synthetic Windows sharing conflict")
                return real_replace(source, target)
            with patch("shape_harness.storage.os.replace", side_effect=racing_reader):
                atomic_json(path, {"version": "new"})
            self.assertEqual(read_json(path), {"version": "new"})
            self.assertEqual(len(calls), 3)
            self.assertEqual(list(Path(directory).glob(".state-*.tmp")), [])

    def test_bundle_hash_covers_dependency_and_matches_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"; source.mkdir()
            (source / "candidate.py").write_text("import helper\n")
            (source / "helper.py").write_text("VALUE = 1\n")
            manifest = snapshot(source, Path(directory) / "frozen")
            self.assertEqual(manifest["sha256"], bundle_hash(source))
            (source / "helper.py").write_text("VALUE = 2\n")
            self.assertNotEqual(manifest["sha256"], bundle_hash(source))
            self.assertEqual(manifest["sha256"], bundle_hash(Path(directory) / "frozen"))

    def test_implementation_snapshot_keeps_code_and_declared_runtime_bytes_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            (source / "assets").mkdir(parents=True)
            implementation = {"candidate.py": b"import helper\r\n", "helper.cu": b"// launch source\n",
                              "assets/constants.json": b'{"scale":  2}\r\n',
                              "assets/kernel.toml": b"tile=32\n", "assets/table.txt": b"1 2\r\n"}
            for name, data in implementation.items():
                (source / name).write_bytes(data)
            for name in ("notes.md", "scratch.txt", "profile.csv", "debug.log", "metadata.json"):
                (source / name).write_text("not part of the implementation", encoding="utf-8")

            initial = snapshot(source, root / "code-only", implementation_only=True)
            self.assertEqual(set(initial["files"]), {"candidate.py", "helper.cu"})
            declarations = [name for name in implementation if name.startswith("assets/")]
            declaration = source / "bundle.json"
            declaration.write_text('{"runtime_files":["assets/table.txt","assets/kernel.toml","assets/constants.json"]}',
                                   encoding="utf-8")
            legacy = snapshot(source, root / "legacy")
            self.assertIn("notes.md", legacy["files"])
            self.assertEqual((root / "legacy/bundle.json").read_bytes(), declaration.read_bytes())

            frozen = root / "frozen"
            manifest = snapshot(source, frozen, implementation_only=True)
            self.assertEqual(set(manifest["files"]), {*implementation, "bundle.json"})
            self.assertEqual(read_json(frozen / "bundle.json"), {"runtime_files": sorted(declarations)})
            self.assertEqual(bundle_hash(source, implementation_only=True), manifest["sha256"])
            self.assertEqual(bundle_hash(frozen, implementation_only=True), manifest["sha256"])
            for name, data in implementation.items():
                self.assertEqual((frozen / name).read_bytes(), data)

            atomic_json(declaration, {"runtime_files": declarations})
            (source / "notes.md").write_text("updated scratch note", encoding="utf-8")
            (source / "metadata.json").write_text("updated undeclared JSON", encoding="utf-8")
            self.assertEqual(bundle_hash(source, implementation_only=True), manifest["sha256"])
            self.assertNotEqual(bundle_hash(source), legacy["sha256"])
            parent = root / "parent"
            self.assertEqual(verified_copy(frozen, parent, manifest["sha256"], implementation_only=True), manifest)
            self.assertEqual(bundle_hash(parent, implementation_only=True), manifest["sha256"])

            (source / "assets/table.txt").write_text("3 4", encoding="utf-8")
            self.assertNotEqual(bundle_hash(source, implementation_only=True), manifest["sha256"])

    def test_implementation_snapshot_rejects_invalid_runtime_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "candidate.py").write_text("# kernel source", encoding="utf-8")
            (source / "data.json").write_text("{}", encoding="utf-8")
            (source / "directory.json").mkdir()
            invalid = (
                ({"runtime_files": "data.json"}, "runtime_files list"),
                ({"runtime_files": ["data.json", "data.json"]}, "Duplicate"),
                ({"runtime_files": ["missing.json"]}, "Missing or non-regular"),
                ({"runtime_files": ["directory.json"]}, "Missing or non-regular"),
                ({"runtime_files": ["../data.json"]}, "Invalid bundle.json runtime file"),
                ({"runtime_files": ["/data.json"]}, "Invalid bundle.json runtime file"),
                ({"runtime_files": ["C:/data.json"]}, "Invalid bundle.json runtime file"),
                ({"runtime_files": ["assets\\data.json"]}, "Invalid bundle.json runtime file"),
                ({"runtime_files": ["__pycache__/data.json"]}, "Invalid bundle.json runtime file"),
                ({"runtime_files": ["notes.md"]}, "Invalid bundle.json runtime file"),
                ({"runtime_files": ["bundle.json"]}, "Invalid bundle.json runtime file"),
                ({"runtime_files": [], "extra": True}, "Invalid bundle.json runtime file manifest"),
            )
            for declaration, reason in invalid:
                with self.subTest(declaration=declaration):
                    atomic_json(source / "bundle.json", declaration)
                    with self.assertRaisesRegex(ValueError, reason):
                        snapshot(source, root / "frozen", implementation_only=True)
            (source / "bundle.json").write_text('{"runtime_files": [], "runtime_files": ["data.json"]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid bundle.json runtime file manifest"):
                bundle_hash(source, implementation_only=True)
            self.assertFalse((root / "frozen").exists())

    def test_implementation_snapshot_rejects_links_even_for_excluded_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "candidate.py").write_text("# kernel source", encoding="utf-8")
            target = root / "external.md"
            target.write_text("outside bundle", encoding="utf-8")
            try:
                (source / "untracked.md").symlink_to(target)
            except OSError:
                self.skipTest("Creating symbolic links requires privileges on this host")
            with self.assertRaisesRegex(ValueError, "Candidate links/junctions are not allowed"):
                snapshot(source, root / "frozen", implementation_only=True)


if __name__ == "__main__":
    unittest.main()
