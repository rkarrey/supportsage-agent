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
