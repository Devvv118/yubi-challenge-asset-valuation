"""Single definition of the output layout:

    <root>/seed_<seed>/{data,baseline,model,stress,ui,benchmark}/

Every command writes through this module, so reruns keep the same structure.
"""
from dataclasses import dataclass
from pathlib import Path

SECTIONS = ("data", "baseline", "model", "stress", "ui", "benchmark")


@dataclass(frozen=True)
class OutputLayout:
    root: Path
    seed: int

    def folder(self, section: str) -> Path:
        """Return the folder for a section, creating it if needed."""
        if section not in SECTIONS:
            raise ValueError(f"unknown output section: {section}")
        path = Path(self.root) / f"seed_{self.seed}" / section
        path.mkdir(parents=True, exist_ok=True)
        return path
