from supportsage_agent.control import ControlFlags


def test_pause_flag_defaults_false_and_persists_across_instances(tmp_path):
    path = tmp_path / "state" / "state.sqlite"
    a = ControlFlags(path)
    assert a.is_paused() is False
    a.set_paused(True)
    b = ControlFlags(path)
    assert b.is_paused() is True
    b.set_paused(False)
    assert a.is_paused() is False


def test_default_false_when_db_missing(tmp_path):
    flags = ControlFlags(tmp_path / "nope" / "state.sqlite")
    assert flags.is_paused() is False
    assert not (tmp_path / "nope" / "state.sqlite").exists()


# ---- R19: the flag has its own db file; a paused flag in the old (checkpointer) file is honored and migrated ----

import sqlite3  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402

from supportsage_agent.config import Settings  # noqa: E402
from supportsage_agent.control import control_flags  # noqa: E402


def test_settings_have_a_separate_control_db():
    s = Settings()
    assert s.control_db != s.state_db and s.control_db.name == "control.sqlite"


def test_paused_flag_in_the_old_file_is_honored_and_copied_once(tmp_path):
    old, new = tmp_path / "state.sqlite", tmp_path / "control.sqlite"
    ControlFlags(old).set_paused(True)  # written by an earlier version, in the checkpointer's file
    flags = ControlFlags(new, legacy_path=old)
    assert flags.is_paused() is True
    assert ControlFlags(new).is_paused() is True  # copied into the new file
    ControlFlags(old).set_paused(False)  # the old file is no longer consulted
    assert flags.is_paused() is True
    flags.set_paused(False)
    assert flags.is_paused() is False


def test_unpaused_or_missing_old_flag_reads_false(tmp_path):
    old, new = tmp_path / "state.sqlite", tmp_path / "control.sqlite"
    assert ControlFlags(new, legacy_path=old).is_paused() is False
    sqlite3.connect(old).close()  # an old file without the table (a checkpointer db)
    assert ControlFlags(new, legacy_path=old).is_paused() is False


def test_flag_read_does_not_block_on_a_write_transaction_in_the_checkpointer_file(tmp_path):
    settings = replace(Settings(), state_db=tmp_path / "state.sqlite", control_db=tmp_path / "control.sqlite")
    flags = control_flags(settings)
    flags.set_paused(True)
    holder = sqlite3.connect(settings.state_db)
    holder.execute("CREATE TABLE t (x)")
    holder.execute("BEGIN EXCLUSIVE")
    holder.execute("INSERT INTO t VALUES (1)")
    try:
        started = time.monotonic()
        assert flags.is_paused() is True
        flags.set_paused(False)
        assert flags.is_paused() is False
        assert time.monotonic() - started < 1.0
    finally:
        holder.rollback()
        holder.close()
