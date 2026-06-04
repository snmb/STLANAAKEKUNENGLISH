from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any


@lru_cache(maxsize=None)
def load_table(filename: str) -> dict[str, Any]:
    with resources.files(__name__).joinpath(filename).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def table_item(filename: str, key: str) -> dict[str, Any]:
    table = load_table(filename)
    try:
        value = table[key]
    except KeyError as exc:
        choices = ", ".join(sorted(k for k in table if not k.startswith("_")))
        raise KeyError(f"{key!r} is not in {filename}; choices: {choices}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"{filename}:{key} is not an object")
    return value


def table_choices(filename: str) -> list[str]:
    table = load_table(filename)
    return sorted(k for k in table if not k.startswith("_"))
