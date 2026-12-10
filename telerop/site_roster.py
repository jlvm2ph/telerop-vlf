from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from .cohort import EXTERNAL, INTERNAL, SPLITS, Photograph


@dataclass(frozen=True)
class SiteReference:
    patients: int
    images: int
    device: str | None


SITE_REFERENCE = {
    "NICU-A": SiteReference(782, 5124, "RetCam-3"),
    "NICU-B": SiteReference(654, 4287, "Phoenix"),
    "NICU-C": SiteReference(521, 3456, "RetCam-3"),
    "NICU-D": SiteReference(468, 2891, "Pictor"),
    "NICU-E": SiteReference(422, 2634, "Phoenix"),
    "NICU-F": SiteReference(78, 186, None),
    "NICU-G": SiteReference(65, 162, None),
}


def patient_count(rows: Sequence[Photograph]) -> int:
    return len({r.subject for r in rows})


def site_comparison(rows: Sequence[Photograph]) -> dict[str, Any]:
    sites = {}
    for name, reference in SITE_REFERENCE.items():
        selected = [r for r in rows if r.site == name]
        recorded = Counter(r.device for r in selected if r.device)
        observed_patients = patient_count(selected)
        sites[name] = {
            "reported": {
                "patients": reference.patients,
                "images": reference.images,
                "device": reference.device,
            },
            "observed": {
                "patients": observed_patients,
                "images": len(selected),
                "documented_devices": dict(recorded),
                "missing_device": len(selected) - sum(recorded.values()),
            },
            "size_agrees": (
                (observed_patients, len(selected)) == (reference.patients, reference.images)
                if selected
                else None
            ),
        }
    internal = [r for r in rows if r.site in INTERNAL]
    external = [r for r in rows if r.site in EXTERNAL]
    splits = {}
    for split in (*SPLITS, "unassigned"):
        part = [row for row in internal if (row.split or "unassigned") == split]
        splits[split] = {"patients": patient_count(part), "images": len(part)}
    return {
        "scope": "Descriptive comparison to Table II and sections IV.A and V.A. Size agreement alone cannot identify the published cohort.",
        "sites": sites,
        "internal_mask_references": {"observed": sum(bool(r.mask) for r in internal), "reported": 892},
        "internal_split": splits,
        "external": {"patients": patient_count(external), "images": len(external)},
    }
