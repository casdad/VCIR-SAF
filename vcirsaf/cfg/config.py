"""Loader and validator for the project-level YAML configurations.

configs/ is human-readable configuration; vcirsaf.cfg.constants is the source of
truth for every frozen number. This module keeps the two from drifting:

* a method config (configs/method/*.yaml) is rejected if any value under
  "constants:" disagrees with the registry, so a stale YAML can never silently
  change a result;
* a dataset config (configs/datasets/*.yaml) is rejected if it names an adapter
  that vcirsaf.data.datasets does not implement;
* an experiment recipe (configs/experiments/*.yaml) is rejected if the script or
  the referenced configs do not exist.

Usage::

    python -m vcirsaf.cfg.config                    # validate every shipped config
    python -m vcirsaf.cfg.config configs/experiments/main_realiad.yaml --command
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from . import constants, settings

#: adapter keys understood by vcirsaf.data.datasets.pools
DATASET_ADAPTERS = frozenset({"LOCO", "MVTec", "VisA", "Real-IAD-QS"})


class ConfigError(ValueError):
    """A configuration file is malformed or disagrees with the code."""


def _yaml():
    try:
        import yaml
    except ModuleNotFoundError as error:  # pragma: no cover - dependency guard
        raise ConfigError(
            "PyYAML is required to read configs/; install it with "
            "pip install pyyaml") from error
    return yaml


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the project root, not the CWD."""
    path = Path(path)
    return path if path.is_absolute() else settings.ROOT / path


def load(path: str | Path) -> dict[str, Any]:
    """Read one YAML config and validate it by its declared sections."""
    path = resolve(path)
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")
    spec = _yaml().safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ConfigError(f"{path}: top level must be a mapping")

    if "constants" in spec:
        _check_method(spec, path)
    if "classes" in spec:
        _check_dataset(spec, path)
    if "script" in spec:
        _check_experiment(spec, path)
    return spec


def dataset(name: str) -> dict[str, Any]:
    return load(Path("configs") / "datasets" / f"{name}.yaml")


def method(name: str) -> dict[str, Any]:
    return load(Path("configs") / "method" / f"{name}.yaml")


def experiment(name: str) -> dict[str, Any]:
    return load(Path("configs") / "experiments" / f"{name}.yaml")


def _check_method(spec: dict, path: Path) -> None:
    """Every declared constant must equal the frozen registry value."""
    declared = spec.get("constants") or {}
    if not isinstance(declared, dict):
        raise ConfigError(f"{path}: constants must be a mapping")
    drift = []
    for name, value in declared.items():
        try:
            frozen = constants.get(name).value
        except KeyError:
            drift.append(f"{name}: not in the constants registry")
            continue
        if frozen != value:
            drift.append(f"{name}: config={value!r} registry={frozen!r}")
    if drift:
        raise ConfigError(
            f"{path}: constants disagree with vcirsaf/cfg/constants.py "
            f"(edit the registry, not the YAML): " + "; ".join(drift))
    entry = spec.get("entry")
    if entry:
        module = settings.ROOT / Path(*entry.split(".")).with_suffix(".py")
        if not module.is_file():
            raise ConfigError(f"{path}: entry module does not exist: {entry}")


def _check_dataset(spec: dict, path: Path) -> None:
    classes = spec["classes"]
    if not isinstance(classes, list) or not classes:
        raise ConfigError(f"{path}: classes must be a non-empty list")
    if len(set(classes)) != len(classes):
        raise ConfigError(f"{path}: duplicate class names in classes")
    adapter = spec.get("adapter")
    if adapter is not None and adapter not in DATASET_ADAPTERS:
        raise ConfigError(
            f"{path}: unknown adapter {adapter!r}; expected one of "
            f"{sorted(DATASET_ADAPTERS)}")
    for key in ("shots", "seeds"):
        values = spec.get(key)
        if not isinstance(values, list) or not values:
            raise ConfigError(f"{path}: {key} must be a non-empty list")


def _check_experiment(spec: dict, path: Path) -> None:
    for key in ("script", "dataset", "method"):
        value = spec.get(key)
        if not value:
            raise ConfigError(f"{path}: missing {key}")
        if not resolve(value).exists():
            raise ConfigError(f"{path}: {key} does not exist: {value}")


def argv(spec: dict[str, Any], *, python: str = "python") -> list[str]:
    """The recipe as an executable argument vector.

    seeds/shots are inherited from the dataset config when the recipe leaves
    them null, so a recipe never has to repeat them.
    """
    dataset_spec = load(spec["dataset"])
    recipe = dict(spec.get("argv") or {})
    seeds = recipe.get("seeds") or dataset_spec["seeds"]
    shots = recipe.get("shots") or dataset_spec["shots"]

    out = [python, spec["script"]]
    if "dataset" in recipe:
        out += ["--dataset", str(recipe["dataset"])]
    out += ["--seeds", *[str(s) for s in seeds]]
    out += ["--shots", *[str(s) for s in shots]]
    for key in ("out", "scores"):
        if recipe.get(key):
            out += [f"--{key}", str(recipe[key])]
    for key, value in recipe.items():
        if key in ("dataset", "seeds", "shots", "out", "scores"):
            continue
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, list):
            out += [flag, *[str(v) for v in value]]
        elif isinstance(value, bool):
            if value:
                out.append(flag)
        else:
            out += [flag, str(value)]
    return out


def command(spec: dict[str, Any]) -> str:
    """Render an experiment recipe as the equivalent shell command line."""
    parts = argv(spec)
    lines, current = [parts[0] + " " + parts[1]], []
    index = 2
    while index < len(parts):
        token = parts[index]
        if token.startswith("--"):
            if current:
                lines.append(" ".join(current))
            current = [token]
            index += 1
        else:
            current.append(token)
            index += 1
    if current:
        lines.append(" ".join(current))
    return " \\".join([lines[0]]) + "\n    " + "\n    ".join(lines[1:])


def missing_inputs(spec: dict[str, Any]) -> list[str]:
    """Declared requires: paths that are absent, in declaration order."""
    return [str(path) for path in (spec.get("requires") or [])
            if not resolve(path).exists()]


def check_all() -> dict[str, int]:
    """Validate every shipped config; return a per-kind count."""
    counts = {}
    for kind in ("datasets", "method", "experiments"):
        paths = sorted((settings.CONFIG_DIR / kind).glob("*.yaml"))
        for path in paths:
            load(path)
        counts[kind] = len(paths)
    return counts


def main(argv_: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a configs/ YAML file, or print its command line.")
    parser.add_argument("path", nargs="?", help="YAML file (omit to validate all)")
    parser.add_argument("--command", action="store_true",
                        help="print the equivalent shell command")
    args = parser.parse_args(argv_)

    try:
        if args.path is None:
            for kind, count in check_all().items():
                print(f"  [ OK ] configs/{kind}: {count} files")
            return 0
        spec = load(args.path)
        print(f"  [ OK ] {args.path}")
        if args.command:
            print(command(spec))
        return 0
    except ConfigError as error:
        print(f"  [FAIL] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
