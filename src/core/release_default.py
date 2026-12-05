import os

DEFAULTS = {
    "": "1",
}


def raw(name: str) -> str:
    return os.environ.get(name, DEFAULTS[name])
