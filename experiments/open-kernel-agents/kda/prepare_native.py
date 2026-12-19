"""Verify frozen archives and build the task-visible subset of native KDA skills."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tarfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "upstream-lock.json"
VIEW = ROOT / "agent-skills"
VIEW_MANIFEST = ROOT / "agent-skill-files.json"
PATTERNS = ("low-sm-utilization", "memory-bound", "register-pressure", "tail-effect")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def open_archives(stack):
    archives = {}
    for name, spec in json.loads(LOCK.read_text(encoding="utf-8")).items():
        path = ROOT / spec["archive"]
        if digest(path.read_bytes()) != spec["sha256"]:
            raise ValueError(f"archive SHA-256 mismatch: {path}")
        if "install_patch" in spec:
            patch = ROOT / spec["install_patch"]
            if digest(patch.read_bytes()) != spec["install_patch_sha256"]:
                raise ValueError(f"compatibility patch SHA-256 mismatch: {patch}")
        archives[name] = stack.enter_context(tarfile.open(path, "r:gz"))
    return archives


def archive_file(archive, path):
    matches = [m for m in archive.getmembers() if m.name.partition("/")[2] == path]
    if len(matches) != 1 or not matches[0].isfile():
        raise ValueError(f"expected one regular archive member: {path}")
    with archive.extractfile(matches[0]) as source:
        return source.read()


def wiki_excerpt(source):
    text = source.decode("utf-8")
    _, metadata, body = text.split("---\n", 2)
    selected_keys = ("id:", "title:", "type:", "symptoms:")
    fields = [line for line in metadata.splitlines() if line.startswith(selected_keys)]
    if len(fields) != len(selected_keys):
        raise ValueError("unexpected KernelWiki pattern metadata")
    excerpt = re.search(r"(?ms)^## Symptom\n.*?^## Likely Causes\n.*?(?=^## )", body)
    if not excerpt:
        raise ValueError("expected KernelWiki Symptom and Likely Causes sections")
    return ("---\n" + "\n".join(fields) + "\n---\n\n" + excerpt.group().rstrip() + "\n").encode()


def view_files(archives):
    license_bytes = archive_file(archives["source"], "third_party_licenses/MIT-hanlab.txt")
    files = {f"{name}/LICENSE": license_bytes for name in ("KernelWiki", "ncu-report-skill")}
    for name in ("KernelWiki", "ncu-report-skill"):
        files[f"{name}/SKILL.md"] = (ROOT / "native-views" / f"{name}.md").read_bytes()
    for name in ("query.py", "_wiki_root.py"):
        path = f"scripts/{name}"
        files[f"KernelWiki/{path}"] = archive_file(archives["kernelwiki"], path)
    files["KernelWiki/data/tags.yaml"] = b"{}\n"
    for name in PATTERNS:
        path = f"wiki/patterns/{name}.md"
        files[f"KernelWiki/{path}"] = wiki_excerpt(archive_file(archives["kernelwiki"], path))
    for name in ("05-analysis-dimensions.md", "06-diagnosis-playbook.md"):
        path = f"reference/{name}"
        files[f"ncu-report-skill/{path}"] = archive_file(archives["ncu"], path)
    return files


def inventory(root):
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError(f"expected a regular directory: {root}")
    paths = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"invalid agent skill entry: {path}")
        paths.add(path.relative_to(root).as_posix())
    return paths


def check_or_build(files, check):
    paths = inventory(VIEW)
    expected = set(files)
    for filename in files:
        expected.update(parent.as_posix() for parent in PurePosixPath(filename).parents)
    expected.discard(".")
    if extra := paths - expected:
        raise ValueError(f"unexpected agent skill entries: {sorted(extra)}")

    manifest = json.dumps({name: digest(data) for name, data in files.items()}, sort_keys=True, indent=2) + "\n"
    if check:
        if paths != expected or VIEW_MANIFEST.read_text(encoding="utf-8") != manifest:
            raise ValueError("agent skill view inventory does not match the frozen inputs")
        for name, data in files.items():
            if (VIEW / name).read_bytes() != data:
                raise ValueError(f"agent skill view file differs: {name}")
    else:
        for name, data in files.items():
            path = VIEW / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        VIEW_MANIFEST.write_bytes(manifest.encode())


def unpack_humanize(archive, destination):
    destination.mkdir(parents=True, exist_ok=False)
    for member in archive.getmembers():
        root, _, name = member.name.partition("/")
        path = PurePosixPath(name)
        if not root.startswith("humanize-") or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe Humanize archive entry: {member.name}")
        if member.isdir():
            (destination / name).mkdir(parents=True, exist_ok=True)
        elif member.isfile() and name:
            with archive.extractfile(member) as source:
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read())
                target.chmod(member.mode & 0o777)
        else:
            raise ValueError(f"unexpected Humanize archive entry: {member.name}")


def install_humanize(archive):
    if os.name != "posix":
        raise ValueError("Humanize installation runs in HISTORICAL_WSL")
    tools_path = ROOT / "native-tools" / "humanize-codex-compat"
    if tools_path.resolve() != tools_path:
        raise ValueError(f"expected a project-owned tools path: {tools_path}")
    tools_path.mkdir(parents=True, exist_ok=True)
    codex_home = tools_path / "codex"
    xdg_config = tools_path / "xdg"
    command_bin = tools_path / "bin"
    temp = tools_path / "tmp"
    for path in (codex_home, xdg_config, command_bin, temp):
        path.mkdir(exist_ok=False)
    source = tools_path / "source"
    unpack_humanize(archive, source)
    patch = ROOT / "patches" / "humanize-codex-stable-hooks.patch"
    subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch)], cwd=source, check=True)
    subprocess.run(
        [str(source / "scripts/install-skills-codex.sh"), "--command-bin-dir", str(command_bin)],
        cwd=tools_path,
        env={**os.environ, "CODEX_HOME": str(codex_home), "XDG_CONFIG_HOME": str(xdg_config), "TMPDIR": str(temp)},
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify archives and the exported view without writing")
    parser.add_argument("--install-humanize", action="store_true", help="install into separate HISTORICAL_WSL project directories without logging in")
    args = parser.parse_args()
    if args.check and args.install_humanize:
        parser.error("--check and --install-humanize are mutually exclusive")

    with ExitStack() as stack:
        archives = open_archives(stack)
        check_or_build(view_files(archives), args.check)
        if args.install_humanize:
            install_humanize(archives["humanize"])
    print("Pinned archives and task-visible native skill inventory verified.")


if __name__ == "__main__":
    main()
