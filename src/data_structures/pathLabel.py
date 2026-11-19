from dataclasses import dataclass
from src.data_structures.graph import CostVector


@dataclass(slots=True)
class PathLabel:
    node: int                           # target node of this path
    cost: CostVector
    trade_off_idx: int                  # trade off index used at the last edge
    prev_label: "PathLabel | None"
    isExtended: bool = False
    isPruned: bool = False
