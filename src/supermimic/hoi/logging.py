"""Training progress serialization."""

import json


def append_json(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
