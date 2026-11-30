import pytest
from release_notes import (
    PullRequest,
    changelog_section,
    drop_promotions,
    first_time_contributors,
    pr_numbers,
    previous_tag,
    render,
)

CHANGELOG = """# Changelog

## [0.2.0] - 2026-12-01

- Added a thing.

## [0.1.0] - 2026-07-16

First release.

[0.2.0]: https://github.com/o/r/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/o/r/releases/tag/v0.1.0
"""

GENERATED = """## What's Changed
* Fix A by @alice in https://github.com/o/r/pull/12
* Add B by @owner in https://github.com/o/r/pull/10
* Port https://github.com/other/x/pull/999 by @bob in https://github.com/o/r/pull/13
* Fix A by @alice in https://github.com/o/r/pull/12

## New Contributors
* @alice made their first contribution in https://github.com/o/r/pull/12

**Full Changelog**: https://github.com/o/r/compare/v0.1.0...v0.2.0
"""


def pr(number: int, **overrides: object) -> PullRequest:
    fields: dict[str, object] = {
        "number": number,
        "title": f"PR {number}",
        "author": "owner",
        "is_bot": False,
        "association": "OWNER",
        "head_ref": f"feature/{number}",
        "head_in_repo": True,
        "base_ref": "main",
        "labels": frozenset(),
    }
    fields.update(overrides)
    return PullRequest(**fields)  # type: ignore[arg-type]


def test_changelog_section_stops_at_next_section_and_link_definitions() -> None:
    assert changelog_section(CHANGELOG, "0.2.0") == "- Added a thing."
    assert changelog_section(CHANGELOG, "0.1.0") == "First release."


@pytest.mark.parametrize("version", ["0.3.0", "0.1"])
def test_changelog_section_missing_fails(version: str) -> None:
    with pytest.raises(SystemExit, match="no '## \\["):
        changelog_section(CHANGELOG, version)


def test_previous_tag_picks_highest_older_semver() -> None:
    tags = ["v0.1.10", "v0.1.9", "v0.2.0", "nightly", "v0.1.2"]
    assert previous_tag(tags, "0.2.0") == "v0.1.10"
    assert previous_tag(tags, "0.1.2") is None
    assert previous_tag(["v0.1.0"], "0.1.0") is None


def test_generated_notes_parsing() -> None:
    assert pr_numbers(GENERATED, "o/r") == [12, 10, 13]
    assert first_time_contributors(GENERATED) == {"alice"}


def test_drop_promotions_drops_only_integration_branch_merges() -> None:
    feature = pr(1, base_ref="develop")
    promotion = pr(2, head_ref="develop")
    fork = pr(3, head_ref="develop", head_in_repo=False, author="alice", association="CONTRIBUTOR")
    stacked_base = pr(4, head_ref="feat/a")
    stacked_top = pr(5, head_ref="feat/b", base_ref="feat/a")
    kept = [feature, fork, stacked_base, stacked_top]
    assert drop_promotions([feature, promotion, fork, stacked_base, stacked_top]) == kept


def test_render_credits_community_and_links_compare() -> None:
    prs = [
        pr(12, title="Fix A", author="alice", association="CONTRIBUTOR", labels=frozenset({"bug"})),
        pr(10, title="Add B"),
        pr(11, title="Bump x", author="dependabot[bot]", is_bot=True, association="NONE"),
    ]
    notes = render(
        repo="o/r", version="0.2.0", summary="- Added a thing.", prs=prs, first_timers={"alice"}, prev="v0.1.0"
    )
    assert notes == (
        "# Release v0.2.0\n"
        "\n"
        "- Added a thing.\n"
        "\n"
        "## Bugfixes\n"
        "\n"
        "* Fix A (#12) by @alice\n"
        "\n"
        "## Other changes\n"
        "\n"
        "* Add B (#10) by @owner\n"
        "* Bump x (#11) by @dependabot[bot]\n"
        "\n"
        "## Community contributions\n"
        "\n"
        "The following contributors made changes in this release. Thank you!\n"
        "\n"
        "* @alice (first contribution)\n"
        "    * Fix A (#12)\n"
        "\n"
        "**PyPI**: https://pypi.org/project/lenslapse/0.2.0/ (`pip install lenslapse==0.2.0`)\n"
        "**Full Changelog**: [`v0.1.0...v0.2.0`](https://github.com/o/r/compare/v0.1.0...v0.2.0)\n"
    )


def test_render_without_labels_uses_one_changes_section_and_no_compare_for_first_release() -> None:
    notes = render(repo="o/r", version="0.1.0", summary="First release.", prs=[pr(1)], first_timers=set(), prev=None)
    assert "## Changes\n\n* PR 1 (#1) by @owner\n" in notes
    assert "Other changes" not in notes
    assert "Community contributions" not in notes
    assert "Full Changelog" not in notes
