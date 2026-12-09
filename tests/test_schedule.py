"""Indexing schedule (plan item 20): window arithmetic and interval resolution.

The schedule logic is pure (no env, no clock): the poll loop passes the settings
values and the current local time, so everything here is tested with fixed
datetimes.
"""
from datetime import datetime

from rag.indexer.schedule import (
    parse_window,
    resolve_interval_sec,
    seconds_until_window_open,
    window_allows,
)


def _at(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 9, hour, minute)


# --- parse_window ---------------------------------------------------------------

def test_parse_window_valid():
    assert parse_window("09:00-17:00") == ((9, 0), (17, 0))
    # single-digit hours and surrounding whitespace are accepted
    assert parse_window(" 22:00-6:30 ") == ((22, 0), (6, 30))


def test_parse_window_empty_and_invalid():
    assert parse_window("") is None
    assert parse_window("   ") is None
    assert parse_window("09:00") is None             # no range
    assert parse_window("09:00-17") is None          # half a range
    assert parse_window("24:00-25:00") is None       # hours out of range
    assert parse_window("09:60-17:00") is None       # minutes out of range
    assert parse_window("0900-1700") is None         # wrong shape
    assert parse_window("abc-def") is None


# --- window_allows ----------------------------------------------------------------

def test_window_allows_empty_or_invalid_spec_is_unrestricted():
    for h in (0, 9, 17, 23):
        assert window_allows(_at(h), "")
    # an invalid spec must never silently stop the indexing (fail-open)
    assert window_allows(_at(12), "garbage")


def test_window_allows_inside_and_outside():
    assert window_allows(_at(9), "09:00-17:00")        # start boundary inclusive
    assert window_allows(_at(16, 59), "09:00-17:00")
    assert not window_allows(_at(17), "09:00-17:00")   # end boundary exclusive
    assert not window_allows(_at(8, 59), "09:00-17:00")


def test_window_allows_overnight_window():
    assert window_allows(_at(23), "22:00-06:00")
    assert window_allows(_at(0), "22:00-06:00")
    assert window_allows(_at(5, 59), "22:00-06:00")
    assert not window_allows(_at(6), "22:00-06:00")
    assert not window_allows(_at(12), "22:00-06:00")


def test_window_allows_degenerate_24h_window():
    # start == end is a full day, not an empty window
    assert window_allows(_at(0), "09:00-09:00")
    assert window_allows(_at(13, 30), "09:00-09:00")


# --- seconds_until_window_open ------------------------------------------------------

def test_seconds_until_window_open_zero_inside_or_no_window():
    assert seconds_until_window_open(_at(12), "09:00-17:00") == 0
    assert seconds_until_window_open(_at(23), "22:00-06:00") == 0   # overnight, inside
    assert seconds_until_window_open(_at(12), "") == 0
    assert seconds_until_window_open(_at(12), "garbage") == 0


def test_seconds_until_window_open_before_start():
    assert seconds_until_window_open(_at(8, 59), "09:00-17:00") == 60
    assert seconds_until_window_open(_at(0), "09:00-17:00") == 9 * 3600


def test_seconds_until_window_open_after_end_waits_for_tomorrow():
    # 17:00 is outside; the next start is tomorrow 09:00 -> 16 hours
    assert seconds_until_window_open(_at(17), "09:00-17:00") == 16 * 3600


def test_seconds_until_window_open_overnight():
    assert seconds_until_window_open(_at(12), "22:00-06:00") == 10 * 3600
    assert seconds_until_window_open(_at(7), "22:00-06:00") == 15 * 3600
    # 05:59 is still inside the overnight window
    assert seconds_until_window_open(_at(5, 59), "22:00-06:00") == 0


def test_seconds_until_window_open_never_lands_early():
    # minute granularity: the wait is a whole number of minutes to the start,
    # so waking up after it can only be at or after the boundary
    for spec, hour, minute in (("09:00-17:00", 8, 59), ("22:00-06:00", 21, 0),
                               ("09:00-17:00", 3, 15)):
        wait = seconds_until_window_open(_at(hour, minute), spec)
        assert wait % 60 == 0 and wait > 0
        assert not window_allows(_at(hour, minute), spec)


# --- resolve_interval_sec -----------------------------------------------------------

def test_resolve_interval_sec_falls_back_to_poll_seconds():
    assert resolve_interval_sec("", 300) == 300          # unset -> legacy value
    assert resolve_interval_sec("0", 300) == 300         # zero -> legacy value
    assert resolve_interval_sec("-5", 300) == 300        # negative -> legacy value
    assert resolve_interval_sec("garbage", 300) == 300   # invalid -> legacy value


def test_resolve_interval_sec_positive_wins():
    assert resolve_interval_sec("60", 300) == 60
    assert resolve_interval_sec(" 120 ", 300) == 120
    assert resolve_interval_sec("1", 300) == 1
