import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))            # for `from _stub import ...`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
