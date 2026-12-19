"""Fetch captured tensor inputs and verify them against their pinned LFS digests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch_asset(asset):
    target = ROOT / 'assets' / asset['sha256'] / Path(asset['path']).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == asset['size'] and digest(target) == asset['sha256']:
        return
    temporary = target.with_suffix('.partial')
    try:
        subprocess.run([
            'curl.exe', '--fail', '--location', '--silent', '--show-error', '--retry', '2',
            '--max-time', '240', '--output', str(temporary), asset['url'],
        ], check=True, capture_output=True, text=True)
        if temporary.stat().st_size != asset['size'] or digest(temporary) != asset['sha256']:
            raise ValueError(f"LFS digest or size mismatch for {asset['path']}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', nargs='+')
    args = parser.parse_args()
    assets = {}
    for task in args.tasks:
        inventory = json.loads((ROOT / 'data' / task / 'inventory.json').read_text())
        for asset in inventory['assets'].values():
            assets[asset['sha256'], Path(asset['path']).name] = asset
    total = len(assets)
    print(f'{total} assets, {sum(asset["size"] for asset in assets.values()) / 2**20:.1f} MiB', flush=True)
    errors = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [(asset, pool.submit(fetch_asset, asset)) for asset in assets.values()]
        for index, (asset, job) in enumerate(jobs, start=1):
            try:
                job.result()
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                errors += 1
                print(f"{asset['path']}: {getattr(error, 'stderr', None) or error}", flush=True)
            if index % 20 == 0 or index == total:
                print(f'{index}/{total} processed, {errors} errors', flush=True)
    return bool(errors)


if __name__ == '__main__':
    raise SystemExit(main())
