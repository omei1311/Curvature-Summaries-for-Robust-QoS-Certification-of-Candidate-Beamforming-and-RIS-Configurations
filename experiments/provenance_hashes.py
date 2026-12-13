"""Resolve the source hashes recorded by each study against the shipped sources or the pre-guard snapshot.

The fresh validation, scale, equal-workload, moment-ablation, one-moment and channel-law runs
(2026-11-20 to 2026-11-24) recorded the SHA-256 of the curvature-moment sources as they were
before the guarded binary64 path of Appendix B was added on 2026-11-24. Those earlier files
are kept under SOURCE_SNAPSHOT with their original relative paths, so every recorded digest
resolves to the code that produced the record. New runs use the guarded sources shipped at the
top level; their records must match those files directly."""

from hashlib import sha256

SOURCE_SNAPSHOT = "source_snapshot_pre_guard_20261124"
GUARDED_SOURCES = (
    "results_v631_curvature_moments/curvature.py",
    "results_v631_curvature_moments/witness_audit.py",
    "results_v635_one_moment/one_moment.py",
)


def file_sha256(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_recorded_hashes(root, expected, snapshot=SOURCE_SNAPSHOT):
    """Return {name: "current" | snapshot} after checking each recorded digest against the
    shipped file first and then against its snapshot copy."""
    resolved = {}
    for name, digest in expected.items():
        current = root / name
        if current.is_file() and file_sha256(current) == digest:
            resolved[name] = "current"
            continue
        archived = root / snapshot / name
        assert archived.is_file() and file_sha256(archived) == digest, name
        resolved[name] = snapshot
    return resolved


def verify_pre_guard_record(root, expected, snapshot=SOURCE_SNAPSHOT):
    """A record written before the guard must name the guarded sources by their pre-guard digests."""
    resolved = verify_recorded_hashes(root, expected, snapshot)
    named = [name for name in GUARDED_SOURCES if name in expected]
    assert named, "record names no guarded source"
    assert all(resolved[name] == snapshot for name in named), resolved
    return resolved
