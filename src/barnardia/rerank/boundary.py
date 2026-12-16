"""A bounded second look at candidates near a cascade cutoff."""

from dataclasses import asdict, dataclass
from typing import Self

from barnardia._rust import boundary_order

from .retrieval import validate_weight


@dataclass(frozen=True)
class Boundary:
    """Keep a prefix, then adjust the retrieval prior and favor incumbents."""

    protected: int
    depth: int
    weight: float
    bonus: float

    def __post_init__(self) -> None:
        if type(self.protected) is not int or type(self.depth) is not int:
            raise ValueError("protected and depth must be integers")
        if not 0 <= self.protected < self.depth <= 2**63 - 1:
            raise ValueError("expected 0 <= protected < depth")

        validate_weight(self.weight)
        validate_weight(self.bonus)

    def validate(self, shortlist: int | None) -> None:
        if type(shortlist) is not int or not self.protected < shortlist < self.depth:
            raise ValueError("expected protected < shortlist < depth")

    def order(self, scores: list[float], shortlist: int, retrieval_weight: float) -> list[int]:
        self.validate(shortlist)
        return boundary_order(scores, shortlist, retrieval_weight, **asdict(self))

    @classmethod
    def parse(cls, value: str) -> Self:
        """Parse the four comma-separated CLI fields."""
        protected, depth, weight, bonus = value.split(",")
        return cls(int(protected), int(depth), float(weight), float(bonus))

    @classmethod
    def from_report(cls, report: dict) -> Self | None:
        if "boundary" not in report:
            return None

        fields = report["boundary"]
        if not isinstance(fields, dict) or set(fields) != {"protected", "depth", "weight", "bonus"}:
            raise ValueError("invalid boundary settings")
        policy = cls(**fields)
        policy.validate(report.get("shortlist"))
        return policy
