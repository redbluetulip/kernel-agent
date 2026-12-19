import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cli import main
if __name__ == "__main__":
    main("check_selection_fidelity")
