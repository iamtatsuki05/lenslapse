"""Write the GitHub release notes for one version, in the style of huggingface/transformers.

The notes open with the version's section of CHANGELOG.md, list every merged PR as
"Title (#N) by @author", credit contributors outside the maintainers by name, and end with the
compare link. PR data comes from GitHub's generate-notes API and the pulls API via `gh api`.

    python3 scripts/release_notes.py --version 0.1.4 --target <sha> > release-notes.md
"""

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

MAINTAINER_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
# long-lived branches whose PRs into main only promote changes already listed via their own PRs
INTEGRATION_BRANCHES = {"develop"}
# first matching label wins; PRs with none of these go under "Other changes"
CATEGORIES = [
    ("New features", {"enhancement"}),
    ("Bugfixes", {"bug"}),
    ("Documentation", {"documentation"}),
    ("Dependencies", {"dependencies"}),
]


@dataclass(frozen=True)
class PullRequest:
    number: int
    title: str
    author: str
    is_bot: bool
    association: str
    head_ref: str
    head_in_repo: bool
    base_ref: str
    labels: frozenset[str]


def changelog_section(changelog: str, version: str) -> str:
    """Body of the `## [version]` section, without its heading."""
    match = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|^\[[^\]]+\]: |\Z)", changelog, re.M | re.S)
    body = match.group(1).strip() if match else ""
    if not body:
        raise SystemExit(f"CHANGELOG.md has no '## [{version}]' section; add one before releasing {version}.")
    return body


def _semver(tag: str) -> tuple[int, int, int] | None:
    match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", tag)
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def previous_tag(tags: list[str], version: str) -> str | None:
    current = _semver(f"v{version}")
    if current is None:
        raise SystemExit(f"version {version!r} is not X.Y.Z")
    older = [(v, t) for t in tags if (v := _semver(t)) is not None and v < current]
    return max(older)[1] if older else None


def pr_numbers(generated: str, repo: str) -> list[int]:
    """PR numbers in the order GitHub's generated "What's Changed" list gives them."""
    changed = generated.split("## New Contributors")[0]
    # anchored to the line end: a PR title may itself contain another PR's URL
    found = re.findall(rf" in https://github\.com/{re.escape(repo)}/pull/(\d+)$", changed, re.M)
    return [int(n) for n in dict.fromkeys(found)]


def first_time_contributors(generated: str) -> set[str]:
    return set(re.findall(r"^\* @(\S+) made their first contribution", generated, re.M))


def drop_promotions(prs: list[PullRequest]) -> list[PullRequest]:
    """Drop PRs that only merge an integration branch into another (e.g. develop -> main)."""
    # a fork may name its head branch develop too, so only this repo's own branches count
    return [pr for pr in prs if not (pr.head_in_repo and pr.head_ref in INTEGRATION_BRANCHES)]


def render(
    *,
    repo: str,
    version: str,
    summary: str,
    prs: list[PullRequest],
    first_timers: set[str],
    prev: str | None,
) -> str:
    tag = f"v{version}"
    lines = [f"# Release {tag}", "", summary, ""]

    sections: dict[str, list[PullRequest]] = {}
    for pr in prs:
        name = next((title for title, labels in CATEGORIES if pr.labels & labels), "Other changes")
        sections.setdefault(name, []).append(pr)
    if list(sections) == ["Other changes"]:
        sections = {"Changes": sections["Other changes"]}
    for name in [title for title, _ in CATEGORIES] + ["Other changes", "Changes"]:
        if name in sections:
            lines += [f"## {name}", ""]
            lines += [f"* {pr.title} (#{pr.number}) by @{pr.author}" for pr in sections[name]]
            lines.append("")

    community: dict[str, list[PullRequest]] = {}
    for pr in prs:
        if not pr.is_bot and pr.association not in MAINTAINER_ASSOCIATIONS:
            community.setdefault(pr.author, []).append(pr)
    if community:
        lines += [
            "## Community contributions",
            "",
            "The following contributors made changes in this release. Thank you!",
            "",
        ]
        for author, authored in community.items():
            lines.append(f"* @{author}" + (" (first contribution)" if author in first_timers else ""))
            lines += [f"    * {pr.title} (#{pr.number})" for pr in authored]
        lines.append("")

    lines.append(f"**PyPI**: https://pypi.org/project/lenslapse/{version}/ (`pip install lenslapse=={version}`)")
    if prev:
        lines.append(f"**Full Changelog**: [`{prev}...{tag}`](https://github.com/{repo}/compare/{prev}...{tag})")
    return "\n".join(lines) + "\n"


def _gh(*args: str) -> str:
    result = subprocess.run(["gh", "api", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"gh api {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout


def _fetch_pr(repo: str, number: int) -> PullRequest:
    data = json.loads(_gh(f"repos/{repo}/pulls/{number}"))
    return PullRequest(
        number=number,
        title=data["title"].strip(),
        author=data["user"]["login"],
        is_bot=data["user"]["type"] == "Bot",
        association=data["author_association"],
        head_ref=data["head"]["ref"],
        head_in_repo=(data["head"]["repo"] or {}).get("full_name") == repo,
        base_ref=data["base"]["ref"],
        labels=frozenset(label["name"] for label in data["labels"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="X.Y.Z, without the leading v")
    parser.add_argument("--target", required=True, help="commit the v<version> tag points (or will point) at")
    parser.add_argument("--repo", default="iamtatsuki05/lenslapse")
    parser.add_argument("--changelog", type=Path, default=Path("CHANGELOG.md"))
    args = parser.parse_args()

    summary = changelog_section(args.changelog.read_text(encoding="utf-8"), args.version)
    tags = json.loads(_gh("--paginate", "--slurp", f"repos/{args.repo}/tags"))
    prev = previous_tag([t["name"] for page in tags for t in page], args.version)

    request = ["-X", "POST", f"repos/{args.repo}/releases/generate-notes"]
    request += ["-f", f"tag_name=v{args.version}", "-f", f"target_commitish={args.target}"]
    if prev:
        request += ["-f", f"previous_tag_name={prev}"]
    generated = json.loads(_gh(*request))["body"]

    prs = drop_promotions([_fetch_pr(args.repo, n) for n in pr_numbers(generated, args.repo)])
    sys.stdout.write(
        render(
            repo=args.repo,
            version=args.version,
            summary=summary,
            prs=prs,
            first_timers=first_time_contributors(generated),
            prev=prev,
        )
    )


if __name__ == "__main__":
    main()
