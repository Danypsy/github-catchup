"""Unit tests for the pure helpers of the ``github-catchup`` workflow.

The activities themselves call the GitHub, Slack and Mistral APIs through
connectors that only resolve inside a real on-behalf-of execution, so they are
covered by the deployed run, not here. Everything that parses, filters and
formats is pure and tested below.
"""

import pydantic
import pytest
from worker.workflows.github_catchup import (
    CatchupInput,
    PullRequest,
    _as_items,
    _batches,
    _fill_missing_summaries,
    _find_slack_user_id,
    _parse_merged_pull_requests,
    _parse_open_pull_requests,
    _unwrap_tool_result,
    build_recap,
)


def make_pr(number: int, **overrides: object) -> PullRequest:
    fields: dict[str, object] = {
        "number": number,
        "title": f"PR {number}",
        "body": f"Body {number}",
        "url": f"https://github.com/owner/repo/pull/{number}",
        "author": "octocat",
    }
    fields.update(overrides)
    return PullRequest(**fields)  # type: ignore[arg-type]


class TestCatchupInput:
    def test_valid_input_is_normalized(self) -> None:
        data = CatchupInput(repo="  owner/repo  ", since_date=" 2026-01-31 ")
        assert data.repo == "owner/repo"
        assert data.since_date == "2026-01-31"

    @pytest.mark.parametrize("repo", ["repo", "owner/repo/extra", "/repo", "owner/", ""])
    def test_invalid_repo_is_rejected(self, repo: str) -> None:
        with pytest.raises(pydantic.ValidationError):
            CatchupInput(repo=repo, since_date="2026-01-31")

    @pytest.mark.parametrize("since_date", ["31-01-2026", "2026-13-01", "2026-02-30", "yesterday", ""])
    def test_invalid_since_date_is_rejected(self, since_date: str) -> None:
        with pytest.raises(pydantic.ValidationError):
            CatchupInput(repo="owner/repo", since_date=since_date)


class TestUnwrapToolResult:
    def test_unwraps_mcp_envelope_with_json_text(self) -> None:
        result = {"content": [{"type": "text", "text": '{"items": [1, 2]}'}]}
        assert _unwrap_tool_result(result) == {"items": [1, 2]}

    def test_unwraps_mcp_envelope_with_plain_text(self) -> None:
        result = {"content": [{"type": "text", "text": "not json"}]}
        assert _unwrap_tool_result(result) == "not json"

    def test_passes_through_a_bare_list(self) -> None:
        assert _unwrap_tool_result([{"number": 1}]) == [{"number": 1}]

    def test_passes_through_a_plain_dict(self) -> None:
        assert _unwrap_tool_result({"number": 1}) == {"number": 1}


class TestAsItems:
    def test_reads_items_key(self) -> None:
        assert _as_items({"items": [{"number": 1}, "junk"]}) == [{"number": 1}]

    def test_reads_a_bare_list(self) -> None:
        assert _as_items([{"number": 1}]) == [{"number": 1}]

    def test_returns_empty_for_unknown_shapes(self) -> None:
        assert _as_items({"unexpected": []}) == []
        assert _as_items("text") == []
        assert _as_items(None) == []


class TestParseMergedPullRequests:
    def test_maps_search_results(self) -> None:
        payload = {
            "items": [
                {
                    "number": 42,
                    "title": "Add feature",
                    "body": "Does the thing",
                    "html_url": "https://github.com/owner/repo/pull/42",
                    "user": {"login": "octocat"},
                    "pull_request": {"merged_at": "2026-01-20T10:00:00Z"},
                }
            ]
        }
        prs = _parse_merged_pull_requests(payload)
        assert len(prs) == 1
        pr = prs[0]
        assert pr.number == 42
        assert pr.title == "Add feature"
        assert pr.body == "Does the thing"
        assert pr.url == "https://github.com/owner/repo/pull/42"
        assert pr.author == "octocat"
        assert pr.merged_at == "2026-01-20T10:00:00Z"
        assert pr.draft is False
        assert pr.review_requested is False

    def test_tolerates_missing_fields(self) -> None:
        prs = _parse_merged_pull_requests({"items": [{"number": 7}]})
        assert prs[0].number == 7
        assert prs[0].title == ""
        assert prs[0].merged_at is None
        assert prs[0].author == ""


class TestParseOpenPullRequests:
    def test_drops_drafts_and_flags_requested_reviewers(self) -> None:
        payload = [
            {
                "number": 1,
                "title": "Ready",
                "draft": False,
                "html_url": "https://github.com/owner/repo/pull/1",
                "user": {"login": "octocat"},
                "requested_reviewers": ["hubot"],
            },
            {
                "number": 2,
                "title": "Work in progress",
                "draft": True,
                "html_url": "https://github.com/owner/repo/pull/2",
                "user": {"login": "octocat"},
                "requested_reviewers": [],
            },
            {
                "number": 3,
                "title": "No reviewers yet",
                "draft": False,
                "html_url": "https://github.com/owner/repo/pull/3",
                "user": {"login": "octocat"},
                "requested_reviewers": [],
            },
        ]
        prs = _parse_open_pull_requests(payload)
        assert [pr.number for pr in prs] == [1, 3]
        assert prs[0].review_requested is True
        assert prs[1].review_requested is False


class TestFindSlackUserId:
    def test_finds_user_id_in_detailed_text(self) -> None:
        text = (
            "User ID: U098AULC740\nUsername: giboulotdany\nDisplay Name: \n"
            "Real Name: D G\nEmail: giboulotdany@gmail.com\nTimezone: Europe/Brussels\n"
        )
        assert _find_slack_user_id(text) == "U098AULC740"

    def test_returns_none_for_text_without_user_id(self) -> None:
        assert _find_slack_user_id("giboulotdany ()\nStatus: \n") is None

    def test_finds_top_level_user_id(self) -> None:
        assert _find_slack_user_id({"user_id": "U098AULC740"}) == "U098AULC740"

    def test_finds_nested_id(self) -> None:
        payload = {"profile": {"user": {"id": "U098AULC740", "name": "dany"}}}
        assert _find_slack_user_id(payload) == "U098AULC740"

    def test_finds_id_in_a_list(self) -> None:
        assert _find_slack_user_id([{"id": "U098AULC740"}]) == "U098AULC740"

    def test_returns_none_when_absent(self) -> None:
        assert _find_slack_user_id({"profile": {"name": "dany"}}) is None
        assert _find_slack_user_id({"id": "C0123CHANNEL"}) is None
        assert _find_slack_user_id({"id": "U123"}) is None


class TestBatches:
    def test_splits_into_sized_batches(self) -> None:
        prs = [make_pr(number) for number in range(1, 26)]
        batches = _batches(prs, 10)
        assert [len(batch) for batch in batches] == [10, 10, 5]

    def test_empty_list_gives_no_batch(self) -> None:
        assert _batches([], 10) == []


class TestFillMissingSummaries:
    def test_falls_back_to_the_title(self) -> None:
        prs = [make_pr(1, summary="Résumé IA"), make_pr(2)]
        _fill_missing_summaries(prs)
        assert prs[0].summary == "Résumé IA"
        assert prs[1].summary == "PR 2"


class TestBuildRecap:
    def test_formats_both_sections_with_links_and_summaries(self) -> None:
        merged = [make_pr(1, summary="Ajoute la feature X")]
        awaiting = [make_pr(2, summary="Corrige le bug Y", review_requested=True)]
        recap = build_recap("owner/repo", "2026-01-01", merged, awaiting)
        assert "*Rattrapage GitHub — owner/repo* (depuis le 2026-01-01)" in recap
        assert "*Fusionnées (1)*" in recap
        assert "• <https://github.com/owner/repo/pull/1|#1> — Ajoute la feature X" in recap
        assert "*En attente de revue (1)*" in recap
        assert "• <https://github.com/owner/repo/pull/2|#2> — Corrige le bug Y — revue demandée" in recap

    def test_marks_empty_sections(self) -> None:
        recap = build_recap("owner/repo", "2026-01-01", [], [])
        assert "*Fusionnées (0)*" in recap
        assert "_Aucune PR fusionnée depuis cette date._" in recap
        assert "*En attente de revue (0)*" in recap
        assert "_Aucune PR en attente de revue._" in recap

    def test_uses_the_title_when_the_summary_is_empty(self) -> None:
        recap = build_recap("owner/repo", "2026-01-01", [make_pr(1)], [])
        assert "— PR 1" in recap
