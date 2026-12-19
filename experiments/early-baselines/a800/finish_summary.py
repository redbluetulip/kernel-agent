from pathlib import Path
import time,subprocess
r=Path('/path/to/remote/atrex-experiments/luna-medium-pilot-20261021')
for _ in range(720):
    if (r/'finished.json').exists() or (r/'failure.json').exists():
        subprocess.run(['/path/to/remote/atrex-env/bin/python',str(r/'summarize_pilot.py'),str(r)],check=True)
        break
    time.sleep(15)
