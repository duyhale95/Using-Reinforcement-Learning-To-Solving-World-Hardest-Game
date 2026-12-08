"""Environment selection and score thresholds."""

from .level1 import Level1AI
from .level2 import Level2AI
from .level3 import Level3AI

LEVELS = {"Level1": Level1AI, "Level2": Level2AI, "Level3": Level3AI}
WIN_SCORES = {"Level1": 6, "Level2": 6, "Level3": 1}
