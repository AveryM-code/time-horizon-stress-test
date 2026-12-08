# Lets the tests import the project's modules (horizonModel, trendModel, ...)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
