"""Query the execution's visible Archive. All operations use CPU only."""

import argparse
import difflib
import json
import os
from pathlib import Path
import sys
import time
import uuid

from evaluate import read


def rpc(operation, args):
    ipc = Path(__file__).resolve().parent / ".harness-ipc"
    request = json.dumps({"op": "archive", "query": operation, "args": args},
                         ensure_ascii=False).encode("utf-8")
    if len(request) > 4096:
        raise ValueError("Archive request exceeds 4 KiB")
    if read(ipc / "state.json", 4096).get("active") is not True:
        raise RuntimeError("Archive service is inactive")
    ident = uuid.uuid4().hex
    temporary = ipc / (ident + ".tmp")
    with temporary.open("xb") as stream:
        stream.write(request)
    os.replace(temporary, ipc / (ident + ".request.json"))
    deadline = time.monotonic() + 60
    response = ipc / (ident + ".response.json")
    while time.monotonic() < deadline:
        try:
            return read(response, 8 * 1024 * 1024)
        except FileNotFoundError:
            if read(ipc / "state.json", 4096).get("active") is not True:
                raise RuntimeError("Archive service stopped")
            time.sleep(0.05)
    raise TimeoutError("Archive response timed out")


def files(directory):
    return {p.relative_to(directory).as_posix(): p for p in directory.rglob("*") if p.is_file()}


def compare(left, right):
    before, after = (files(Path(row["path"])) for row in (left, right))
    for name in sorted(set(before) | set(after)):
        old = before[name].read_bytes() if name in before else None
        new = after[name].read_bytes() if name in after else None
        if old == new:
            continue
        old_name = left["candidate_id"] + "/" + name if old is not None else "/dev/null"
        new_name = right["candidate_id"] + "/" + name if new is not None else "/dev/null"
        print(f"Files: {old_name} -> {new_name}")
        try:
            old_lines = [] if old is None else old.decode("utf-8").splitlines(keepends=True)
            new_lines = [] if new is None else new.decode("utf-8").splitlines(keepends=True)
        except UnicodeDecodeError:
            print("Binary content differs")
            continue
        for line in difflib.unified_diff(old_lines, new_lines, fromfile=old_name, tofile=new_name):
            sys.stdout.write(line)
            if not line.endswith("\n"):
                sys.stdout.write("\n\\ No newline at end of file\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    listing = sub.add_parser("list", help="List visible submissions and evaluation IDs")
    sub.add_parser("show", help="Read one submission receipt").add_argument("submission")
    evidence = sub.add_parser("evidence", help="Locate a submission's public evidence or read one file")
    evidence.add_argument("submission")
    evidence.add_argument("--file", help="Public evidence file to write byte-for-byte to stdout")
    shapes = sub.add_parser("shapes", help="Show coverage, verdicts and latency by attempt")
    shapes.add_argument("candidate")
    for command in (listing, shapes):
        command.add_argument("--after", default="", help="Continue after next_after from the preceding page")
        command.add_argument("--limit", type=int, default=25, help="Maximum rows on this page, from 1 to 50")
    source = sub.add_parser("source", help="Locate the exact read-only bundle or read one file")
    source.add_argument("candidate")
    source.add_argument("--file", help="Bundle-relative file to write byte-for-byte to stdout")
    diff = sub.add_parser("diff", help="Compare two archived bundles")
    diff.add_argument("left")
    diff.add_argument("right")
    report = sub.add_parser("report", help="Record your description of a submitted change")
    report.add_argument("candidate")
    report.add_argument("description")
    sub.add_parser("base", help="Declare the actual editing base for your next submission").add_argument("candidate")
    args = parser.parse_args()
    values = {
        "list": [], "show": [getattr(args, "submission", None)],
        "evidence": [getattr(args, "submission", None)] + ([args.file] if getattr(args, "file", None) else []),
        "shapes": [getattr(args, "candidate", None)],
        "source": [getattr(args, "candidate", None)] + ([args.file] if getattr(args, "file", None) else []),
        "diff": [getattr(args, "left", None), getattr(args, "right", None)],
        "report": [getattr(args, "candidate", None), getattr(args, "description", None)],
        "base": [getattr(args, "candidate", None)],
    }
    request = values[args.operation]
    if args.operation in ("list", "shapes"):
        request += [args.after, str(args.limit)]
    response = rpc(args.operation, request)
    if response.get("status") == "ok" and args.operation == "diff":
        compare(*response["sources"])
    elif response.get("status") == "ok" and args.operation == "evidence" and args.file:
        sys.stdout.buffer.write(Path(response["files"][args.file]).read_bytes())
    elif response.get("status") == "ok" and args.operation == "source" and args.file:
        directory = Path(response["sources"][0]["path"])
        if args.file not in files(directory):
            raise ValueError("File is absent from the archived bundle")
        sys.stdout.buffer.write((directory / args.file).read_bytes())
    else:
        print(json.dumps(response, indent=2, ensure_ascii=False))
    return int(response.get("status") != "ok")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
