"""Shared data structures. Everything here serialises to plain JSON."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field

# Track lifecycle
TENTATIVE, CONFIRMED, LOST, EXPIRED, REJECTED = "TENTATIVE", "CONFIRMED", "LOST", "EXPIRED", "REJECTED"
# Bogie / association statuses
UNCERTAIN, INCOMPLETE = "UNCERTAIN", "INCOMPLETE"
ASSIGNED, UNASSIGNED = "ASSIGNED", "UNASSIGNED"


@dataclass
class Detection:
    frame: int
    ts: float  # seconds
    class_id: int
    class_name: str
    conf: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in source pixels
    hist: list[float] | None = None  # small colour histogram, optional appearance feature

    @property
    def w(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def h(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Detection":
        d = dict(d)
        d["bbox"] = tuple(d["bbox"])
        return cls(**d)


@dataclass
class Track:
    """One physical object. Base class; use WheelTrack or ComponentTrack."""

    track_id: str
    observations: list[Detection] = field(default_factory=list)
    state: str = TENTATIVE
    confirmed: bool = False
    merged_from: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    @property
    def first_frame(self) -> int:
        return self.observations[0].frame

    @property
    def last_frame(self) -> int:
        return self.observations[-1].frame

    @property
    def mean_conf(self) -> float:
        return sum(o.conf for o in self.observations) / len(self.observations)

    def class_votes(self) -> dict[str, float]:
        votes: dict[str, float] = defaultdict(float)
        for o in self.observations:
            votes[o.class_name] += o.conf
        return dict(votes)

    @property
    def class_name(self) -> str:
        votes = self.class_votes()
        return max(sorted(votes), key=lambda k: votes[k])

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name if self.observations else None,
            "class_votes": {k: round(v, 3) for k, v in self.class_votes().items()},
            "state": self.state,
            "confirmed": self.confirmed,
            "merged_from": self.merged_from,
            "flags": self.flags,
            "observations": [o.to_dict() for o in self.observations],
        }

    @classmethod
    def from_dict(cls, d: dict):
        return cls(
            track_id=d["track_id"],
            observations=[Detection.from_dict(o) for o in d["observations"]],
            state=d["state"],
            confirmed=d["confirmed"],
            merged_from=list(d["merged_from"]),
            flags=list(d["flags"]),
        )


class WheelTrack(Track):
    """The only track type accepted by odometry and bogie reconstruction."""


class ComponentTrack(Track):
    """Any non-wheel component. Never used as bogie evidence."""


def require_wheels(tracks) -> None:
    """Hard guard for the wheel-only rule."""
    for t in tracks:
        if not isinstance(t, WheelTrack):
            raise TypeError(f"wheel-only stage received {type(t).__name__} {t.track_id}")


@dataclass
class Axle:
    axle_id: str
    wheel_ids: list[str]
    s: float  # position along the train, increasing in order of appearance
    segment: int
    frame: int  # representative frame (middle of the observations)
    first_frame: int
    last_frame: int
    quality: float


@dataclass
class Bogie:
    bogie_id: str
    sequence: int
    status: str
    confidence: float
    axles: list[Axle]
    wheel_ids: list[str]
    first_frame: int
    last_frame: int
    first_ts: float
    last_ts: float
    segment: int
    evidence: dict
    wagon_id: str | None = None
    wagon_status: str = "UNKNOWN"

    @property
    def s0(self) -> float:
        return min(a.s for a in self.axles)

    @property
    def s1(self) -> float:
        return max(a.s for a in self.axles)

    @property
    def center(self) -> float:
        return (self.s0 + self.s1) / 2

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Bogie":
        d = dict(d)
        d["axles"] = [Axle(**a) for a in d["axles"]]
        return cls(**d)


@dataclass
class Association:
    track_id: str
    status: str  # ASSIGNED / UNCERTAIN / UNASSIGNED
    bogie_id: str | None  # set only when ASSIGNED
    candidate_bogie_id: str | None
    confidence: float
    evidence: dict

    def to_dict(self) -> dict:
        return asdict(self)
