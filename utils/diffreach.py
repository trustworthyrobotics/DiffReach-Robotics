"""Import the pinned checkout under the same src namespace the engine uses."""

from pathlib import Path
import sys

engine = Path(__file__).resolve().parents[1] / "DiffReach"
if not (engine / "src" / "reachability.py").is_file():
    raise ImportError("Run git submodule update --init --recursive to install DiffReach.")
sys.path.insert(0, str(engine))

from src.reachability import CT_Ctl_Reach, CT_Plan_Reach, DT_Plan_Reach
from src.utils.box_set import calculate_volume, prepare_initial_set_v2

__all__ = ["CT_Ctl_Reach", "CT_Plan_Reach", "DT_Plan_Reach", "calculate_volume", "prepare_initial_set_v2"]
