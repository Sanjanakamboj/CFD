"""Read case artifacts and produce stable, line-addressable evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re


TEXT_SUFFIXES = {".log", ".txt", ".dict", ".json", ""}
MAX_FILES = 200
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_LINE_CHARS = 20_000


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    file: str
    line: int
    text: str
    signals: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["signals"] = list(self.signals)
        return value


SIGNAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("high_courant", re.compile(r"Courant Number.*max:\s*(?:[2-9]|\d{2,})", re.I)),
    ("floating_point", re.compile(r"floating point|sigfpe|nan", re.I)),
    ("non_orthogonal", re.compile(r"non-orthogonality.*(?:7[5-9]|[89]\d)", re.I)),
    ("mesh_failure", re.compile(r"failed.*mesh|mesh.*failed", re.I)),
    ("mass_error", re.compile(r"continuity errors.*cumulative.*(?:e[+-]?0[1-9]|[1-9]\.)", re.I)),
    ("reverse_flow", re.compile(r"reverse flow|backflow", re.I)),
    ("wall_function", re.compile(r"wall function|nutWallFunction|omegaWallFunction", re.I)),
    ("high_y_plus", re.compile(r"y\+.*(?:[2-9]\d{2}|\d{4,})", re.I)),
    ("solver_stalled", re.compile(r"No Iterations\s+[2-9]\d{2,}|not converg|stagnat", re.I)),
    ("strict_tolerance", re.compile(r"tolerance\s+1e-(?:1[0-9]|[2-9]\d)", re.I)),
    ("residual_oscillation", re.compile(r"oscillat|residual.*(?:rose|increased)", re.I)),
    ("negative_state", re.compile(r"negative (?:temperature|density|pressure)|Tmin\s*=\s*-", re.I)),
    ("steady_solver", re.compile(r"application\s+(?:simpleFoam|rhoSimpleFoam)", re.I)),
    ("transient_signal", re.compile(r"vortex shedding|periodic lift|Strouhal", re.I)),
    ("dimension_error", re.compile(r"inconsistent dimensions|dimension mismatch", re.I)),
    ("pressure_singular", re.compile(r"singular.*pressure|pressure.*singular|cannot set reference", re.I)),
    ("unbounded_scheme", re.compile(r"div\(phi,(?:U|T)\).*Gauss linear(?!Upwind)", re.I)),
    ("overshoot", re.compile(r"overshoot|boundedness.*failed|max\(U\).*(?:e\+0[3-9]|[1-9]\d{3})", re.I)),
    ("relaxation_high", re.compile(r"relaxationFactors|(?:U|p)\s+0\.(?:9\d*|[89]\d*)", re.I)),
)


def extract_evidence(case_dir: Path) -> list[Evidence]:
    if not case_dir.is_dir() or case_dir.is_symlink():
        raise ValueError("case directory must be a real directory, not a symlink")
    evidence: list[Evidence] = []
    paths = sorted(case_dir.rglob("*"))
    if len(paths) > MAX_FILES:
        raise ValueError(f"case bundle exceeds the {MAX_FILES}-entry safety limit")
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"symlinks are not allowed in case bundles: {path.relative_to(case_dir)}")
        if not path.is_file() or path.name == "case.json":
            continue
        if path.suffix not in TEXT_SUFFIXES and path.name not in {"fvSolution", "fvSchemes", "controlDict"}:
            continue
        relative = path.relative_to(case_dir).as_posix()
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"case file exceeds the {MAX_FILE_BYTES}-byte safety limit: {relative}")
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for number, text in enumerate(lines, start=1):
            if len(text) > MAX_LINE_CHARS:
                raise ValueError(f"line exceeds the {MAX_LINE_CHARS}-character safety limit: {relative}:L{number}")
            signals = tuple(name for name, pattern in SIGNAL_PATTERNS if pattern.search(text))
            if signals:
                evidence.append(Evidence(f"{relative}:L{number}", relative, number, text.strip(), signals))
    return evidence
