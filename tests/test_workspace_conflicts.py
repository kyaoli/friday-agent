from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from friday_agent.tools import WorkspaceTools


def test_two_agents_replace_one_version_only_once(tmp_path):
    note = tmp_path / "note"
    note.write_text("initial\ncontent")
    ready = Barrier(2)

    def edit(value):
        agent = WorkspaceTools(tmp_path)
        assert agent.read_file("./note", end_line=1) == "initial\n"
        ready.wait(timeout=5)
        try:
            agent.write_file("note", value)
        except ValueError as error:
            assert "WRITE_CONFLICT" in str(error)
            return agent
        return None

    with ThreadPoolExecutor(2) as workers:
        left, right = workers.map(edit, ["left", "right"])
    assert (left is None) != (right is None)
    pending = left or right
    winner = "left" if left is None else "right"
    with pytest.raises(ValueError, match="WRITE_CONFLICT"):
        pending.write_file("note", "blind retry")
    assert pending.read_file("note") == winner
    pending.write_file("note", winner + " merged")
    assert note.read_text() == winner + " merged"


async def test_create_and_external_change_conflicts(tmp_path):
    agent = WorkspaceTools(tmp_path)
    with pytest.raises(FileNotFoundError):
        agent.read_file("note")
    WorkspaceTools(tmp_path).write_file("note", "created")
    status, detail = await agent.execute("write_file", '{"path":"note","content":"lost"}')
    assert status == "error" and "WRITE_CONFLICT" in detail
    assert agent.read_file("note") == "created"
    agent.write_file("note", "second")
    agent.write_file("note", "third")
    await agent.run_shell("printf newer > note")
    with pytest.raises(ValueError, match="WRITE_CONFLICT"):
        agent.write_file("note", "lost")
    assert agent.read_file("note") == "newer"
    (tmp_path / "note").unlink()
    with pytest.raises(ValueError, match="WRITE_CONFLICT"):
        agent.write_file("note", "resurrect")
    assert not (tmp_path / "note").exists()
