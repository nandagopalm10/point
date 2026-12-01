"""scan2bim - out-of-core point cloud to BIM reconstruction engine.

The legacy Cloud2BIM modules (aux_functions, generate_ifc, space_generator,
interior_reconstruction) live at the repository root and are reused here.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

__version__ = "2.0.0"
