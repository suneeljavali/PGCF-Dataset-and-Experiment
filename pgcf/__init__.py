"""
PGCF: Part-Graph Consistency Framework for Occlusion-Robust RGB-T Human Detection

Paper: International Journal of Intelligent Engineering and Systems (IJIES), 2026
Authors: Suneel J S, Dileep M R
NITTE Meenakshi Institute of Technology / VTU Research Centre
"""

from .model import PGCF
from .kcl import KinematicConstraintLikelihood
from .gtc import GraphTransformerConsistency
from .evidential import EvidentialFusion
from .dataset import CMSVDDataset, CMSVDSplit

__version__ = "1.0.0"
__all__ = [
    "PGCF",
    "KinematicConstraintLikelihood",
    "GraphTransformerConsistency",
    "EvidentialFusion",
    "CMSVDDataset",
    "CMSVDSplit",
]

# Anatomical part definitions (6 parts from paper Section 4.1)
PART_NAMES = ["head", "torso", "upper_arm", "lower_arm", "upper_leg", "lower_leg"]
NUM_PARTS = 6

# Kinematic graph edges (anatomically valid connections)
# Format: (part_i_idx, part_j_idx)
KINEMATIC_EDGES = [
    (0, 1),   # head - torso
    (1, 2),   # torso - upper_arm
    (2, 3),   # upper_arm - lower_arm
    (1, 4),   # torso - upper_leg
    (4, 5),   # upper_leg - lower_leg
]

# Occlusion exclusion thresholds (Section 4.1)
PART_CONF_THRESHOLD = 0.5
PART_AREA_MIN_PX2 = 600
RGB_T_PART_IOU_MIN = 0.7
OCCLUSION_MAX = 0.90
