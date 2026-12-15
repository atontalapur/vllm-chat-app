"""The Jira seeder's update and closed-sprint paths, with Jira replaced by a recorder."""

import importlib.util
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "jira_seed.py"
spec = importlib.util.spec_from_file_location("jira_seed", SCRIPT)
assert spec and spec.loader
jira_seed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jira_seed)

BACKLOG: dict[str, Any] = {
    "epics": [{"id": "E1", "summary": "Epic one", "description": "new epic text"}],
    "sprints": [
        {"id": 1, "name": "Sprint 1", "goal": "new goal"},
        {"id": 2, "name": "Sprint 2", "goal": "second goal"},
    ],
    "stories": [
        {"id": "S1-1", "epic": "E1", "sprint": 1, "type": "Story", "points": 3,
         "summary": "Edited summary", "description": "d", "acceptance": ["a"]},
        {"id": "S1-2", "epic": "E1", "sprint": 1, "type": "Story", "points": 2,
         "summary": "Added later", "description": "d", "acceptance": []},
        {"id": "S2-1", "epic": "E1", "sprint": 2, "type": "Story", "points": 1,
         "summary": "Second sprint", "description": "d", "acceptance": []},
    ],
}  # fmt: skip


class FakeJira:
    def __init__(self, closed: set[int] | None = None) -> None:
        self.closed = closed or set()
        self.created: list[dict[str, Any]] = []
        self.updated: dict[str, dict[str, Any]] = {}
        self.sprint_updates: dict[int, tuple[str, str]] = {}
        self.moved: dict[int, list[str]] = {}

    def story_points_field(self, project_key: str) -> str | None:
        return "points"

    def board_id(self, project_key: str) -> int:
        return 7

    def create_issue(self, fields: dict[str, Any]) -> str:
        self.created.append(fields)
        return f"CFT-{100 + len(self.created)}"

    def update_issue(self, key: str, fields: dict[str, Any]) -> None:
        self.updated[key] = fields

    def create_sprint(self, board_id: int, name: str, goal: str) -> int:
        return 99

    def update_sprint(self, sprint_id: int, name: str, goal: str) -> None:
        self.sprint_updates[sprint_id] = (name, goal)

    def sprint_state(self, sprint_id: int) -> str:
        return "closed" if sprint_id in self.closed else "active"

    def move_to_sprint(self, sprint_id: int, keys: list[str]) -> None:
        self.moved[sprint_id] = keys


def seeded() -> dict[str, Any]:
    """A board seeded before S1-2 was added to the backlog."""
    return {
        "epics": {"E1": "CFT-1"},
        "stories": {"S1-1": "CFT-2", "S2-1": "CFT-3"},
        "sprints": {"1": 10, "2": 20},
    }


@pytest.fixture(autouse=True)
def keys_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jira_seed, "KEYS", tmp_path / "docs" / "jira" / ".keys.json")
    monkeypatch.setattr(jira_seed, "ROOT", tmp_path)
    (tmp_path / "docs" / "jira").mkdir(parents=True)


def test_plain_run_creates_only_what_is_missing() -> None:
    jira = FakeJira()
    jira_seed.sync(jira, "CFT", BACKLOG, seeded(), update=False)

    assert [f["summary"] for f in jira.created] == ["Added later"]
    assert jira.updated == {}
    assert jira.sprint_updates == {}


def test_update_rewrites_existing_issues_and_sprint_goals() -> None:
    jira = FakeJira()
    jira_seed.sync(jira, "CFT", BACKLOG, seeded(), update=True)

    assert jira.updated["CFT-1"]["summary"] == "Epic one"
    assert jira.updated["CFT-2"]["summary"] == "Edited summary"
    assert jira.updated["CFT-2"]["points"] == 3
    # An update never re-parents or retypes an issue.
    assert "parent" not in jira.updated["CFT-2"]
    assert "issuetype" not in jira.updated["CFT-2"]
    assert jira.sprint_updates == {10: ("Sprint 1", "new goal"), 20: ("Sprint 2", "second goal")}
    # The story added since the last run is created, not updated.
    assert [f["summary"] for f in jira.created] == ["Added later"]
    assert "CFT-101" not in jira.updated


def test_closed_sprint_is_skipped_and_later_sprints_still_filled(
    capsys: pytest.CaptureFixture[str],
) -> None:
    jira = FakeJira(closed={10})
    jira_seed.sync(jira, "CFT", BACKLOG, seeded(), update=False)

    assert 10 not in jira.moved
    assert jira.moved[20] == ["CFT-3"]
    assert "Sprint 1 is closed, its 2 issues were not moved" in capsys.readouterr().out
