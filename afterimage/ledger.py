"""Reality Ledger (minimal, Stage 3): append-only evidence records and provenance-linked beliefs.

Design rules (tested in tests/test_ledger.py):
* Records are frozen and never edited. Corrections append a new record that supersedes an old one.
* A real observation record can only be created from a sensor observation.
* A belief's status is derived from the sources of its supporting records, never asserted by the caller:
  observed  -> every supporter is a real observation covering the queried view
  inferred  -> supported by a real observation that only partly covers the view
  dreamed   -> only imagination supports it
  unknown   -> nothing supports it
* Evidence confidence is separate from decoder/readout confidence. A crisp dreamed frame is not evidence.
* The ledger only sees the agent's own action history; it never receives simulator truth.
"""

from dataclasses import dataclass, field
from enum import Enum


class Source(str, Enum):
    OBSERVATION = "observation"
    IMAGINATION = "imagination"
    INFERENCE = "inference"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Record:
    id: int
    source: Source
    step: int
    heading: int            # net turn steps since the episode start, from the agent's own actions
    moved: bool             # whether the agent translated since its last real observation
    parents: tuple = ()
    supersedes: int | None = None


@dataclass(frozen=True)
class Belief:
    id: int
    query: str
    probability: float
    status: Source | str
    supporters: tuple
    conflicts: tuple
    updated_at: int


class Ledger:
    def __init__(self):
        self._records = []
        self._beliefs = []
        self._heading = 0
        self._moved = False
        self._step = 0

    # -- writing evidence ------------------------------------------------------------------
    def _add(self, source, parents=(), supersedes=None):
        rec = Record(len(self._records), source, self._step, self._heading, self._moved, tuple(parents), supersedes)
        self._records.append(rec)
        return rec

    def act(self, action):
        """Track the agent's own pose estimate from the actions it issued (left=2, right=3)."""
        self._step += 1
        if action == 2:
            self._heading -= 1
        elif action == 3:
            self._heading += 1
        elif action in (0, 1):
            self._moved = True

    def observe(self, is_sensor_frame):
        if not is_sensor_frame:
            raise ValueError("Only actual sensor frames may become observation records")
        rec = self._add(Source.OBSERVATION)
        self._moved = False
        return rec

    def imagine(self):
        parents = [r.id for r in self._records[-1:]]
        return self._add(Source.IMAGINATION, parents)

    # -- beliefs -----------------------------------------------------------------------------
    def coverage(self, query_heading):
        """How well the latest real observation covers a view at ``query_heading`` (agent-side only)."""
        obs = [r for r in self._records if r.source == Source.OBSERVATION]
        if not obs:
            return Source.UNKNOWN, None
        last = obs[-1]
        if self._moved or any(r.source == Source.IMAGINATION and r.id > last.id and r.moved for r in self._records):
            return Source.IMAGINATION, last
        offset = abs(query_heading - last.heading)
        if offset == 0:
            return Source.OBSERVATION, last
        if offset == 1:
            return Source.INFERENCE, last
        return Source.IMAGINATION, last

    def believe(self, query, readout, base_rate, query_heading=None, weight_partial=0.5, weight_dreamed=0.0):
        """Create a provenance-linked belief from a model readout. ``readout`` is the decoder's raw probability."""
        heading = self._heading if query_heading is None else query_heading
        status, last = self.coverage(heading)
        imagined = [r.id for r in self._records if r.source == Source.IMAGINATION]
        if status == Source.OBSERVATION:
            p, supporters = readout, (last.id,)
        elif status == Source.INFERENCE:
            p = weight_partial * readout + (1 - weight_partial) * base_rate
            supporters = (last.id,)
        elif status == Source.IMAGINATION:
            # Only dreamed content (or a stale view) supports the claim. By default report the prior, not the
            # dream; weight_dreamed (fitted on a calibration split) lets the readout contribute if it earns it.
            p = weight_dreamed * readout + (1 - weight_dreamed) * base_rate
            supporters, status = tuple(imagined[-1:]), "dreamed"
        else:
            p, supporters, status = base_rate, (), "unknown"
        conflicts = ()
        if status == Source.OBSERVATION and imagined:
            # Record that dreamed content exists alongside the supporting observation without trusting it.
            conflicts = tuple(imagined[-1:])
        belief = Belief(len(self._beliefs), query, float(p), status, tuple(supporters), conflicts, self._step)
        self._beliefs.append(belief)
        return belief

    def retract(self, belief, reason_record=None):
        """Append a superseding unknown belief; the old belief stays in the log."""
        new = Belief(len(self._beliefs), belief.query, 0.5, "unknown", (), (belief.id,), self._step)
        self._beliefs.append(new)
        return new

    # -- reporting ---------------------------------------------------------------------------
    def report(self, belief):
        """What the instrument should show for a queried fact, built from the ledger itself."""
        status = belief.status.value if isinstance(belief.status, Source) else belief.status
        return {
            "query": belief.query, "estimate": belief.probability, "status": status,
            "supporting_records": list(belief.supporters), "conflicting_records": list(belief.conflicts),
            "last_update_step": belief.updated_at,
        }

    @property
    def records(self):
        return tuple(self._records)

    @property
    def beliefs(self):
        return tuple(self._beliefs)
