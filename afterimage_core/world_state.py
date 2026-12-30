"""System 1: Persistent World Representation (.aiworld v2).

Canonical, editable, continuously learning representation of any Afterimage environment:
  - Entities (geometry, pose, velocity, machinery params, epistemic properties)
  - First-class epistemic status ('known' | 'assumed' | 'observed' | 'inferred' | 'uncertain')
  - Persistent PhysicalMemoryStore that retains acquired physical understanding across
    save/reload AND transfers relevant memory to similar newly imported environments
  - Chronological ObservationRecord log & versioned counterfactual BranchRecord tree
  - Immutable SHA-256 world_revision chain invalidating stale verifications on any edit
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

EPISTEMIC_STATUSES = ("known", "assumed", "observed", "inferred", "uncertain")


def _canon_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class EpistemicValue:
    """A physical or geometric parameter paired with explicit epistemic provenance & uncertainty."""
    value: Any
    status: str = "assumed"  # known | assumed | observed | inferred | uncertain
    uncertainty: float = 0.0
    provenance: str = "import_default"
    updated_at_revision: str = "init"

    def __post_init__(self) -> None:
        if self.status not in EPISTEMIC_STATUSES:
            raise ValueError(f"Invalid epistemic status '{self.status}'; expected one of {EPISTEMIC_STATUSES}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EpistemicValue":
        return cls(**d)


@dataclass
class EntityState:
    """Canonical object, obstacle, hazard, conveyor, robot, or surface inside a world."""
    entity_id: str
    name: str
    kind: str  # package | conveyor | barrier | hazard_zone | loading_bay | arm | tabletop_actor | static_mesh
    dynamic: bool
    pose: list[float]            # [x, y, z, rx, ry, rz]
    size: list[float]            # [sx, sy, sz]
    velocity: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    properties: dict[str, EpistemicValue] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    machinery_params: dict[str, Any] = field(default_factory=dict)

    def uncertain_property_names(self, min_uncertainty: float = 0.05) -> list[str]:
        return sorted(
            k for k, ev in self.properties.items()
            if ev.status in ("uncertain", "assumed") and float(ev.uncertainty) >= min_uncertainty
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "kind": self.kind,
            "dynamic": self.dynamic,
            "pose": [float(x) for x in self.pose],
            "size": [float(x) for x in self.size],
            "velocity": [float(x) for x in self.velocity],
            "properties": {k: v.to_dict() for k, v in self.properties.items()},
            "tags": list(self.tags),
            "machinery_params": copy.deepcopy(self.machinery_params),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EntityState":
        return cls(
            entity_id=d["entity_id"],
            name=d["name"],
            kind=d["kind"],
            dynamic=bool(d["dynamic"]),
            pose=list(d["pose"]),
            size=list(d["size"]),
            velocity=list(d.get("velocity", [0.0, 0.0, 0.0])),
            properties={k: EpistemicValue.from_dict(v) for k, v in d.get("properties", {}).items()},
            tags=list(d.get("tags", [])),
            machinery_params=copy.deepcopy(d.get("machinery_params", {})),
        )


@dataclass
class ObservationRecord:
    """Recorded demonstration, sensor trace, or video-tracked clip attached to a world."""
    obs_id: str
    label: str
    action: list[float]
    timestamps: list[float]
    actor_path: list[list[float]]
    end_pos: list[float]
    contacts: list[dict[str, Any]] = field(default_factory=list)
    noise_std_m: float = 0.004
    source_kind: str = "recorded_clip"  # recorded_clip | sensor_log | simulator_probe
    world_revision_when_observed: str = ""
    mass_kg: float | None = None
    obs_layout: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        if self.mass_kg is None:
            record.pop("mass_kg")
        if self.obs_layout is None:
            record.pop("obs_layout")
        return record

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ObservationRecord":
        return cls(**d)


@dataclass
class PhysicalMemoryEntry:
    """Persistent learned physical behavior discovered from observations and reusable across sessions/worlds."""
    memory_id: str
    entity_id: str
    entity_kind: str
    tags: list[str]
    mechanism_signature: str      # e.g. 'conveyor_load_drift', 'surface_rough_patch', 'actuator_torque_cap'
    inferred_params: dict[str, float]
    latent_context: list[float]   # compact learned/residual context vector
    confidence: float
    evidence_obs_ids: list[str]
    learned_at_revision: str
    epistemic_label: str = "inferred_from_observation"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PhysicalMemoryEntry":
        return cls(**d)


class PhysicalMemoryStore:
    """Retains acquired physical discoveries across save/reload and supports cross-world transfer."""

    def __init__(self, entries: list[PhysicalMemoryEntry] | None = None) -> None:
        self.entries: dict[str, PhysicalMemoryEntry] = {}
        for e in entries or []:
            self.entries[e.memory_id] = e

    def upsert(self, entry: PhysicalMemoryEntry) -> None:
        self.entries[entry.memory_id] = entry

    def for_entity(self, entity_id: str) -> list[PhysicalMemoryEntry]:
        return [e for e in self.entries.values() if e.entity_id == entity_id]

    def query_transferable(self, entity_kind: str, tags: list[str], min_confidence: float = 0.5) -> list[PhysicalMemoryEntry]:
        """Find relevant learned physical memory entries transferable to a similar newly imported entity."""
        tag_set = set(tags)
        scored: list[tuple[float, PhysicalMemoryEntry]] = []
        for e in self.entries.values():
            if e.entity_kind != entity_kind or e.confidence < min_confidence:
                continue
            overlap = len(tag_set & set(e.tags)) / max(1, len(tag_set | set(e.tags)))
            score = 0.5 * overlap + 0.5 * e.confidence
            scored.append((score, e))
        scored.sort(key=lambda x: (-x[0], x[1].memory_id))
        return [x[1] for x in scored]

    def to_list(self) -> list[dict[str, Any]]:
        return [self.entries[k].to_dict() for k in sorted(self.entries)]

    @classmethod
    def from_list(cls, items: list[dict[str, Any]]) -> "PhysicalMemoryStore":
        return cls([PhysicalMemoryEntry.from_dict(x) for x in items])


@dataclass
class InterventionSpec:
    """Structured counterfactual edit to an entity property, pose, or global environment parameter."""
    intervention_id: str
    description: str
    entity_edits: list[dict[str, Any]] = field(default_factory=list)
    global_edits: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "InterventionSpec":
        return cls(**d)


@dataclass
class BranchRecord:
    """Versioned counterfactual branch binding intervention, world revision, and forecast digest."""
    branch_id: str
    label: str
    parent_branch_id: str | None
    world_revision: str
    intervention: InterventionSpec | None = None
    cached_futures_digest: str | None = None
    selected_action_id: str | None = None
    verification_status: str = "unverified"  # unverified | verified_in_simulator | invalidated_by_edit

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "label": self.label,
            "parent_branch_id": self.parent_branch_id,
            "world_revision": self.world_revision,
            "intervention": self.intervention.to_dict() if self.intervention else None,
            "cached_futures_digest": self.cached_futures_digest,
            "selected_action_id": self.selected_action_id,
            "verification_status": self.verification_status,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BranchRecord":
        return cls(
            branch_id=d["branch_id"],
            label=d["label"],
            parent_branch_id=d.get("parent_branch_id"),
            world_revision=d["world_revision"],
            intervention=InterventionSpec.from_dict(d["intervention"]) if d.get("intervention") else None,
            cached_futures_digest=d.get("cached_futures_digest"),
            selected_action_id=d.get("selected_action_id"),
            verification_status=d.get("verification_status", "unverified"),
        )


class WorldRepresentation:
    """Canonical persistent world state (.aiworld v2) shared by editor, models, and counterfactual engine."""

    SCHEMA_VERSION = "afterimage_aiworld_v2"

    def __init__(
        self,
        *,
        world_id: str,
        title: str,
        domain: str,
        entities: list[EntityState],
        global_properties: dict[str, EpistemicValue] | None = None,
        observations: list[ObservationRecord] | None = None,
        physical_memory: PhysicalMemoryStore | None = None,
        branches: list[BranchRecord] | None = None,
        active_branch_id: str = "main",
    ) -> None:
        self.world_id = world_id
        self.title = title
        self.domain = domain
        self.entities: dict[str, EntityState] = {e.entity_id: e for e in entities}
        self.global_properties: dict[str, EpistemicValue] = global_properties or {
            "gravity": EpistemicValue(9.81, "known", 0.0, "standard_earth"),
        }
        self.observations: list[ObservationRecord] = list(observations or [])
        self.physical_memory = physical_memory or PhysicalMemoryStore()
        self.active_branch_id = active_branch_id
        self.revision = self.compute_revision()
        self.branches: dict[str, BranchRecord] = {}
        if branches:
            for b in branches:
                self.branches[b.branch_id] = b
        else:
            self.branches[active_branch_id] = BranchRecord(
                branch_id=active_branch_id,
                label="Initial Imported World",
                parent_branch_id=None,
                world_revision=self.revision,
            )

    def compute_revision(self) -> str:
        """Deterministic SHA-256 content hash over all entities, global props, observations, & physical memory."""
        payload = {
            "world_id": self.world_id,
            "domain": self.domain,
            "entities": {k: self.entities[k].to_dict() for k in sorted(self.entities)},
            "global_properties": {k: self.global_properties[k].to_dict() for k in sorted(self.global_properties)},
            "observations": [o.to_dict() for o in self.observations],
            "physical_memory": self.physical_memory.to_list(),
        }
        return f"rev_{_canon_hash(payload)[:16]}"

    def refresh_revision(self) -> str:
        self.revision = self.compute_revision()
        if self.active_branch_id in self.branches:
            self.branches[self.active_branch_id].world_revision = self.revision
        return self.revision

    def uncertain_highlights(self, min_uncertainty: float = 0.05) -> list[dict[str, Any]]:
        """List all entities & properties currently flagged as uncertain/assumed for UI highlighting."""
        out = []
        for eid in sorted(self.entities):
            ent = self.entities[eid]
            props = ent.uncertain_property_names(min_uncertainty=min_uncertainty)
            if props:
                out.append({
                    "entity_id": eid,
                    "name": ent.name,
                    "kind": ent.kind,
                    "uncertain_properties": [
                        {"name": p, "value": ent.properties[p].value, "status": ent.properties[p].status, "uncertainty": ent.properties[p].uncertainty}
                        for p in props
                    ],
                })
        return out

    def add_observation(self, obs: ObservationRecord) -> str:
        obs.world_revision_when_observed = self.revision
        self.observations.append(obs)
        return self.refresh_revision()

    def apply_intervention_on_new_branch(self, intervention: InterventionSpec, branch_id: str, label: str) -> "WorldRepresentation":
        """Fork a clean deep copy on a new branch with the intervention applied & fresh revision hash."""
        forked = copy.deepcopy(self)
        parent_id = forked.active_branch_id
        for edit in intervention.entity_edits:
            eid = edit["entity_id"]
            if eid not in forked.entities:
                raise KeyError(f"Unknown entity_id in intervention: {eid}")
            ent = forked.entities[eid]
            if "pose" in edit:
                ent.pose = [float(x) for x in edit["pose"]]
            if "pose_delta" in edit:
                ent.pose = [float(a) + float(b) for a, b in zip(ent.pose, edit["pose_delta"])]
            for pname, pval in edit.get("set_properties", {}).items():
                ent.properties[pname] = EpistemicValue(
                    value=pval, status="known", uncertainty=0.0,
                    provenance=f"intervention:{intervention.intervention_id}",
                )
        for gname, gval in intervention.global_edits.items():
            forked.global_properties[gname] = EpistemicValue(
                value=gval, status="known", uncertainty=0.0,
                provenance=f"intervention:{intervention.intervention_id}",
            )
        forked.active_branch_id = branch_id
        new_rev = forked.compute_revision()
        forked.revision = new_rev
        forked.branches[branch_id] = BranchRecord(
            branch_id=branch_id,
            label=label,
            parent_branch_id=parent_id,
            world_revision=new_rev,
            intervention=intervention,
            verification_status="unverified",
        )
        # Also record child branch metadata in parent so the branch tree is inspectable
        self.branches[branch_id] = copy.deepcopy(forked.branches[branch_id])
        return forked

    def transfer_memory_from(self, donor: "WorldRepresentation", min_confidence: float = 0.5) -> list[str]:
        """Transfer relevant persistent physical memory from a donor world to compatible entities in this world."""
        transferred: list[str] = []
        for eid, ent in self.entities.items():
            matches = donor.physical_memory.query_transferable(ent.kind, ent.tags, min_confidence=min_confidence)
            if not matches:
                continue
            best = matches[0]
            new_entry = PhysicalMemoryEntry(
                memory_id=f"xfer_{eid}_{best.mechanism_signature}",
                entity_id=eid,
                entity_kind=ent.kind,
                tags=list(ent.tags),
                mechanism_signature=best.mechanism_signature,
                inferred_params=copy.deepcopy(best.inferred_params),
                latent_context=list(best.latent_context),
                confidence=round(best.confidence * 0.85, 4),  # honest transfer discount
                evidence_obs_ids=list(best.evidence_obs_ids),
                learned_at_revision=self.revision,
                epistemic_label=f"transferred_from:{donor.world_id}",
            )
            self.physical_memory.upsert(new_entry)
            for k, v in best.inferred_params.items():
                ent.properties[k] = EpistemicValue(
                    value=v, status="inferred", uncertainty=round(max(0.05, 1.0 - new_entry.confidence), 4),
                    provenance=f"memory_transfer:{donor.world_id}", updated_at_revision=self.revision,
                )
            transferred.append(new_entry.memory_id)
        if transferred:
            self.refresh_revision()
        return transferred

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "world_id": self.world_id,
            "title": self.title,
            "domain": self.domain,
            "revision": self.revision,
            "active_branch_id": self.active_branch_id,
            "entities": [self.entities[k].to_dict() for k in sorted(self.entities)],
            "global_properties": {k: self.global_properties[k].to_dict() for k in sorted(self.global_properties)},
            "observations": [o.to_dict() for o in self.observations],
            "physical_memory": self.physical_memory.to_list(),
            "branches": [self.branches[k].to_dict() for k in sorted(self.branches)],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WorldRepresentation":
        if d.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError(f"Unsupported .aiworld schema: {d.get('schema_version')}")
        wr = cls(
            world_id=d["world_id"],
            title=d["title"],
            domain=d["domain"],
            entities=[EntityState.from_dict(e) for e in d["entities"]],
            global_properties={k: EpistemicValue.from_dict(v) for k, v in d["global_properties"].items()},
            observations=[ObservationRecord.from_dict(o) for o in d.get("observations", [])],
            physical_memory=PhysicalMemoryStore.from_list(d.get("physical_memory", [])),
            branches=[BranchRecord.from_dict(b) for b in d.get("branches", [])],
            active_branch_id=d.get("active_branch_id", "main"),
        )
        if wr.revision != d.get("revision"):
            raise ValueError(f"Loaded .aiworld revision mismatch: computed {wr.revision} != stored {d.get('revision')}")
        return wr


def save_aiworld_v2(world: WorldRepresentation, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(world.to_dict(), indent=2), encoding="utf-8")
    return path


def load_aiworld_v2(path: Path) -> WorldRepresentation:
    return WorldRepresentation.from_dict(json.loads(path.read_text(encoding="utf-8")))
