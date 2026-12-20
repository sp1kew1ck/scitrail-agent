"""Shared contracts for structured, evidence-backed assertions."""
import json
import math

SCALAR_TYPES = {"boolean": bool, "integer": int, "number": float, "string": str,
                "strings": list}


def normalize(value, kind):
    expected = SCALAR_TYPES[kind]
    if expected is str:
        if isinstance(value, str) and value.strip():
            return value
    elif expected is list:
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return value
    else:
        if isinstance(value, str):
            token = value.strip()
            try:
                value = json.loads(token.lower() if kind == "boolean" else token)
            except (ValueError, OverflowError):
                raise ValueError(f"Expected {kind}.") from None
        if expected is float and type(value) in (int, float):
            try:
                if math.isfinite(value):
                    return float(value)
            except OverflowError:
                pass
        elif type(value) is expected:
            return value
    raise ValueError(f"Expected {kind}.")


def trusted_observation(item):
    return item.get("kind") == "observation" and item.get("level") in ("config_observation", "executed")


def runtime_source(item):
    if trusted_observation(item):
        return True
    return item.get("kind") == "source" and item.get("path", "").lower().endswith(
        (".py", ".yaml", ".yml", ".toml", ".json", ".ini", ".cfg", ".sh", ".ps1")
    )
