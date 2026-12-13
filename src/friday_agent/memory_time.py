"""Deterministic date parsing and display dates."""

from datetime import UTC, date, datetime
import re


_ISO = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_MONTHS = ("January February March April May June July August September October November December").split()
_MONTH = "|".join(m + "|" + m[:3] for m in _MONTHS)
_EN_DATE = re.compile(rf"\b(?:(\d{{1,2}})\s+({_MONTH})|({_MONTH})\s+(\d{{1,2}})),?\s+(\d{{4}})\b", re.I)
_ZH_DATE = re.compile(r"(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})[日号]")
_CLOCK = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?\b", re.I)
_EN_WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def _absolute(text):
    for pattern in (_ISO, _EN_DATE, _ZH_DATE):
        for match in pattern.finditer(text):
            if pattern is _EN_DATE:
                d1, m1, m2, d2, year = match.groups()
                month = next(i for i, name in enumerate(_MONTHS, 1)
                             if name.casefold().startswith((m1 or m2).casefold()))
                parts = int(year), month, int(d1 or d2)
            else:
                parts = map(int, match.groups())
            try:
                yield match.start(), date(*parts)
            except ValueError:
                continue


def timestamp(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a historical timestamp.")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        calendar = next((d for _, d in _absolute(value)), None)
        if calendar is None:
            raise ValueError("Unsupported historical date format.") from None
        parsed = datetime.combine(calendar, datetime.min.time())
        if match := _CLOCK.search(value):
            hour, minute, second, meridiem = match.groups()
            hour = int(hour)
            if meridiem:
                if not 1 <= hour <= 12:
                    raise ValueError("Invalid historical clock.")
                hour = hour % 12 + (12 if meridiem.casefold() == "pm" else 0)
            parsed = parsed.replace(hour=hour, minute=int(minute), second=int(second or 0))
    return parsed.replace(tzinfo=parsed.tzinfo or UTC).astimezone(UTC)


def calendar_date(display, fallback=None):
    """Use the source's local calendar day when it supplies one."""
    try:
        return datetime.fromisoformat(display).date()
    except ValueError:
        return next((day for _, day in _absolute(display)), fallback)


def display_date(day):
    return f"{day.isoformat()} ({_EN_WEEKDAYS[day.weekday()]})"
