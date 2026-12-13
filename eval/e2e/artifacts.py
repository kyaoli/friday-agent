"""Strict, bounded reading of a model's JSON deliverable; the grader never executes it."""

import json
import os
import stat


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate object key")
        result[key] = value
    return result


def _equal(actual, expected):
    if type(actual) is not type(expected):
        # JSON has one numeric type. true/false are distinct even for 1 and 0.
        return type(actual) in (int, float) and type(expected) in (int, float) and actual == expected
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_equal(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_equal(a, e) for a, e in zip(actual, expected))
    return actual == expected


def grade_object(workspace, expected):
    data = {}
    valid = False
    try:
        fd = os.open(workspace / "result.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= 32768:
                value = json.loads(stream.read(32769), object_pairs_hook=_unique)
                if isinstance(value, dict):
                    data, valid = value, True
    except (OSError, ValueError, RecursionError):
        pass
    return {
        "artifact_fields": valid and data.keys() == expected.keys(),
        **{f"field_{k}": k in data and _equal(data[k], v) for k, v in expected.items()},
    }
