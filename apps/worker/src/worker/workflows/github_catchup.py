"""Catch up on a GitHub repository and post the recap to your own Slack DM.

Given a repository (``owner/name``) and a date, the workflow lists the pull
requests merged since that date and the open, non-draft pull requests still
awaiting review, summarizes each one in a single line with a Mistral model,
and posts the recap to the Slack conversation the triggering user has with
themselves. It runs on behalf of the user who starts it (``on_behalf_of``), so
the GitHub and Slack connectors resolve that user's own credentials.
"""

import json
import re
from datetime import date, timedelta
from typing import Any

import pydantic

import mistralai.workflows as workflows
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    UserMessage,
    chat_parse_to_model,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ConnectorClient,
    connector,
    uses_connectors,
)

github = connector("github_app")
slack = connector("slack")

PAGE_SIZE = 100
MAX_PAGES = 5
SUMMARY_BATCH_SIZE = 10
BODY_MAX_CHARS = 1500
SUMMARY_MODEL = "mistral-medium-latest"


class CatchupInput(pydantic.BaseModel):
    """Input of the workflow: which repository, caught up from which date."""

    repo: str
    since_date: str

    @pydantic.field_validator("repo")
    @classmethod
    def repo_must_be_owner_slash_name(cls, value: str) -> str:
        parts = value.strip().split("/")
        if len(parts) != 2 or not all(parts):
            raise ValueError("repo must look like 'owner/name'")
        return f"{parts[0]}/{parts[1]}"

    @pydantic.field_validator("since_date")
    @classmethod
    def since_date_must_be_iso_calendar_date(cls, value: str) -> str:
        stripped = value.strip()
        try:
            date.fromisoformat(stripped)
        except ValueError:
            raise ValueError("since_date must be a YYYY-MM-DD calendar date") from None
        return stripped


class PullRequest(pydantic.BaseModel):
    """One pull request, as listed by the GitHub connector and then summarized."""

    number: int
    title: str
    body: str
    url: str
    author: str
    draft: bool = False
    review_requested: bool = False
    merged_at: str | None = None
    summary: str = ""


class SummarizedPullRequests(pydantic.BaseModel):
    """The two sections of the recap, each pull request carrying its summary."""

    merged: list[PullRequest]
    awaiting: list[PullRequest]


class CatchupOutput(pydantic.BaseModel):
    """What the workflow returns once the recap has been posted to Slack."""

    repo: str
    since_date: str
    merged_count: int
    awaiting_review_count: int
    recap: str
    posted_to_slack: bool


class _PullRequestSummary(pydantic.BaseModel):
    number: int
    summary: str


class _PullRequestSummaryBatch(pydantic.BaseModel):
    summaries: list[_PullRequestSummary]


def _unwrap_tool_result(result: Any) -> Any:
    """Unwrap the MCP envelope ``{"content": [{"type": "text", "text": ...}]}``."""
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list) and content and isinstance(content[0], dict):
            text = content[0].get("text")
            if isinstance(text, str):
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return text
    return result


def _as_items(payload: Any) -> list[dict[str, Any]]:
    """Return the item dicts of a connector payload, whatever its wrapping."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("items", "pull_requests", "results"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def _author_login(user: Any) -> str:
    if isinstance(user, dict):
        return str(user.get("login") or "")
    return str(user or "")


def _parse_merged_pull_requests(payload: Any) -> list[PullRequest]:
    """Map a ``search_pull_requests`` payload to pull requests."""
    pull_requests = []
    for item in _as_items(payload):
        linked = item.get("pull_request")
        merged_at = linked.get("merged_at") if isinstance(linked, dict) else None
        pull_requests.append(
            PullRequest(
                number=int(item.get("number") or 0),
                title=str(item.get("title") or ""),
                body=str(item.get("body") or ""),
                url=str(item.get("html_url") or ""),
                author=_author_login(item.get("user")),
                merged_at=str(merged_at) if merged_at else None,
            )
        )
    return pull_requests


def _parse_open_pull_requests(payload: Any) -> list[PullRequest]:
    """Map a ``list_pull_requests`` payload, dropping drafts and flagging review requests."""
    pull_requests = []
    for item in _as_items(payload):
        if item.get("draft") is True:
            continue
        pull_requests.append(
            PullRequest(
                number=int(item.get("number") or 0),
                title=str(item.get("title") or ""),
                body=str(item.get("body") or ""),
                url=str(item.get("html_url") or ""),
                author=_author_login(item.get("user")),
                review_requested=bool(item.get("requested_reviewers")),
            )
        )
    return pull_requests


_SLACK_USER_ID_PATTERN = re.compile(r"\bU[A-Z0-9]{8,11}\b")


def _find_slack_user_id(payload: Any) -> str | None:
    """Find a Slack user id (``U...``) in a ``slack_read_user_profile`` result.

    The connector returns human-readable text (``User ID: U...``) rather than
    structured JSON, so strings are scanned with a pattern; dicts and lists are
    walked recursively.
    """
    if isinstance(payload, str):
        match = _SLACK_USER_ID_PATTERN.search(payload)
        return match.group(0) if match else None
    if isinstance(payload, dict):
        for key in ("user_id", "id"):
            value = payload.get(key)
            if isinstance(value, str) and _SLACK_USER_ID_PATTERN.fullmatch(value):
                return value
        for value in payload.values():
            found = _find_slack_user_id(value)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for item in payload:
            found = _find_slack_user_id(item)
            if found is not None:
                return found
    return None


def _batches(items: list[PullRequest], size: int) -> list[list[PullRequest]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def _batch_prompt(pull_requests: list[PullRequest]) -> str:
    blocks = []
    for pr in pull_requests:
        body = pr.body[:BODY_MAX_CHARS]
        blocks.append(f"### PR #{pr.number} — {pr.title}\n{body or '(corps vide)'}")
    return (
        "Tu résumes des pull requests GitHub pour un récapitulatif en français.\n"
        "Pour chaque PR ci-dessous, écris un résumé factuel en UNE seule phrase courte "
        "(20 mots maximum), uniquement à partir du titre et du corps fournis. "
        "N'invente aucun détail absent du texte et ne répète pas le numéro de la PR.\n\n"
        + "\n\n".join(blocks)
    )


def _fill_missing_summaries(pull_requests: list[PullRequest]) -> None:
    """Fall back to the title when the model produced no summary for a pull request."""
    for pr in pull_requests:
        if not pr.summary:
            pr.summary = pr.title


def build_recap(
    repo: str,
    since_date: str,
    merged: list[PullRequest],
    awaiting: list[PullRequest],
) -> str:
    """Format the Slack message (mrkdwn) with the two sections of the recap."""
    lines = [f"*Rattrapage GitHub — {repo}* (depuis le {since_date})", ""]
    lines.append(f"*Fusionnées ({len(merged)})*")
    if merged:
        for pr in merged:
            lines.append(f"• <{pr.url}|#{pr.number}> — {pr.summary or pr.title}")
    else:
        lines.append("_Aucune PR fusionnée depuis cette date._")
    lines.append("")
    lines.append(f"*En attente de revue ({len(awaiting)})*")
    if awaiting:
        for pr in awaiting:
            flag = " — revue demandée" if pr.review_requested else ""
            lines.append(f"• <{pr.url}|#{pr.number}> — {pr.summary or pr.title}{flag}")
    else:
        lines.append("_Aucune PR en attente de revue._")
    return "\n".join(lines)


@workflows.activity(name="fetch-merged-prs", start_to_close_timeout=timedelta(seconds=120))
async def fetch_merged_prs(
    owner: str,
    repo: str,
    since_date: str,
    client: ConnectorClient = Depends(github),
) -> list[PullRequest]:
    """List the pull requests of ``owner/repo`` merged since ``since_date``."""
    pull_requests: list[PullRequest] = []
    for page in range(1, MAX_PAGES + 1):
        result = await client.call_tool(
            tool_name="search_pull_requests",
            arguments={
                "query": f"is:merged merged:>={since_date}",
                "owner": owner,
                "repo": repo,
                "fields": ["number", "title", "body", "html_url", "user", "pull_request"],
                "sort": "updated",
                "order": "desc",
                "perPage": PAGE_SIZE,
                "page": page,
            },
        )
        items = _as_items(_unwrap_tool_result(result))
        pull_requests.extend(_parse_merged_pull_requests(items))
        if len(items) < PAGE_SIZE:
            break
    return pull_requests


@workflows.activity(name="fetch-awaiting-review-prs", start_to_close_timeout=timedelta(seconds=120))
async def fetch_awaiting_review_prs(
    owner: str,
    repo: str,
    client: ConnectorClient = Depends(github),
) -> list[PullRequest]:
    """List the open, non-draft pull requests of ``owner/repo`` awaiting review."""
    pull_requests: list[PullRequest] = []
    for page in range(1, MAX_PAGES + 1):
        result = await client.call_tool(
            tool_name="list_pull_requests",
            arguments={
                "owner": owner,
                "repo": repo,
                "state": "open",
                "fields": [
                    "number",
                    "title",
                    "body",
                    "draft",
                    "html_url",
                    "user",
                    "requested_reviewers",
                ],
                "sort": "updated",
                "direction": "desc",
                "perPage": PAGE_SIZE,
                "page": page,
            },
        )
        items = _as_items(_unwrap_tool_result(result))
        pull_requests.extend(_parse_open_pull_requests(items))
        if len(items) < PAGE_SIZE:
            break
    return pull_requests


@workflows.activity(name="summarize-prs", start_to_close_timeout=timedelta(minutes=5))
async def summarize_prs(
    merged: list[PullRequest],
    awaiting: list[PullRequest],
) -> SummarizedPullRequests:
    """Summarize each pull request in one line, in French.

    Batches that the model fails to answer fall back to the pull request
    title; if every batch fails, the last error is raised so the run fails
    visibly instead of posting a fully degraded recap.
    """
    merged = [pr.model_copy() for pr in merged]
    awaiting = [pr.model_copy() for pr in awaiting]
    all_pull_requests = [*merged, *awaiting]
    batches = _batches(all_pull_requests, SUMMARY_BATCH_SIZE)
    failures = 0
    last_error: Exception | None = None
    for batch in batches:
        request = ChatCompletionRequest(
            model=SUMMARY_MODEL,
            messages=[UserMessage(content=_batch_prompt(batch))],
        )
        try:
            parsed = await chat_parse_to_model(_PullRequestSummaryBatch, request)
        except Exception as error:
            failures += 1
            last_error = error
            continue
        summaries = {
            item.number: item.summary.strip()
            for item in parsed.summaries
            if item.summary.strip()
        }
        for pr in batch:
            if pr.number in summaries:
                pr.summary = summaries[pr.number]
    if batches and failures == len(batches) and last_error is not None:
        raise last_error
    _fill_missing_summaries(all_pull_requests)
    return SummarizedPullRequests(merged=merged, awaiting=awaiting)


@workflows.activity(name="get-slack-self-user-id", start_to_close_timeout=timedelta(seconds=30))
async def get_slack_self_user_id(client: ConnectorClient = Depends(slack)) -> str:
    """Resolve the Slack user id of the triggering user, to DM themselves."""
    result = await client.call_tool(
        tool_name="slack_read_user_profile",
        arguments={"response_format": "detailed"},
    )
    user_id = _find_slack_user_id(_unwrap_tool_result(result))
    if user_id is None:
        raise ValueError("no Slack user id found in the slack_read_user_profile result")
    return user_id


@workflows.activity(
    name="post-slack-recap",
    start_to_close_timeout=timedelta(seconds=30),
    retry_policy_max_attempts=1,
)
async def post_slack_recap(
    user_id: str,
    message: str,
    client: ConnectorClient = Depends(slack),
) -> None:
    """Post the recap to the user's own DM; not retried, a repeat would duplicate the message."""
    await client.call_tool(
        tool_name="slack_send_message",
        arguments={"channel_id": user_id, "message": message},
    )


@workflows.workflow.define(name="github-catchup", on_behalf_of=True)
@uses_connectors(github, slack)
class GitHubCatchupWorkflow:
    """Report merged and awaiting-review pull requests of a repository to your Slack self-DM."""

    @workflows.workflow.entrypoint
    async def run(self, input: CatchupInput) -> CatchupOutput:
        owner, repo = input.repo.split("/", 1)
        merged = await fetch_merged_prs(owner, repo, input.since_date)
        awaiting = await fetch_awaiting_review_prs(owner, repo)
        summarized = await summarize_prs(merged, awaiting)
        recap = build_recap(input.repo, input.since_date, summarized.merged, summarized.awaiting)
        user_id = await get_slack_self_user_id()
        await post_slack_recap(user_id, recap)
        return CatchupOutput(
            repo=input.repo,
            since_date=input.since_date,
            merged_count=len(summarized.merged),
            awaiting_review_count=len(summarized.awaiting),
            recap=recap,
            posted_to_slack=True,
        )
