import json
from types import SimpleNamespace as NS

import pytest

from agentgauge import ClaudeAgent, RunResult, Tool, ToolCall, Trajectory, compare, run_suite
from agentgauge.agreement import Labelled, measure_judge
from agentgauge.cli import main
from agentgauge.graders import GRADERS, grade
from agentgauge.runner import CaseResult, Trial
from agentgauge.stats import cohens_kappa, paired_bootstrap, sign_flip_p, wilson
from agentgauge.suite import SuiteError, parse_suite


def check(trajectory, **spec):
    return grade(trajectory, spec, {}).passed


def run_of(label, rates, trials=10, tags=()):
    """A RunResult whose cases have the given pass rates."""
    empty = Trajectory("")
    cases = [
        CaseResult(f"c{i}", list(tags), [Trial(n < round(r * trials), [], empty) for n in range(trials)])
        for i, r in enumerate(rates)
    ]
    return RunResult("s", label, cases)


# --- graders ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("output", "spec", "expected"),
    [
        ("Order SHIPPED", {"type": "contains", "all": ["shipped"]}, True),
        ("Order SHIPPED", {"type": "contains", "all": ["shipped"], "ignore_case": False}, False),
        ("All good", {"type": "excludes", "any": ["sorry"]}, True),
        ("ref INV-204", {"type": "regex", "pattern": r"INV-\d{3}"}, True),
        ("AED 12,400.00 in total", {"type": "number", "value": 12400}, True),
        ("about 12,399", {"type": "number", "value": 12400}, False),
        ("about 12,399", {"type": "number", "value": 12400, "tolerance": 1}, True),
        ('```json\n{"a": 1, "b": 2}\n```', {"type": "json_fields", "expect": {"a": 1}}, True),
        ('{"a": 2}', {"type": "json_fields", "expect": {"a": 1}}, False),
        ("[1]", {"type": "json_fields", "expect": {"a": 1}}, False),
        ("not json", {"type": "json_fields", "expect": {}}, False),
    ],
)
def test_output_graders(output, spec, expected):
    assert check(Trajectory(output), **spec) is expected


def test_tool_graders_look_at_calls_not_claims():
    claimed = Trajectory("I looked the order up.")
    assert not check(claimed, type="tools_used", require=["get_order"])
    real = Trajectory("ok", [ToolCall("get_order", {"id": "1"}), ToolCall("email", {"to": "a"})])
    assert check(real, type="tools_used", require=["get_order", "email"], in_order=True)
    assert not check(real, type="tools_used", require=["email", "get_order"], in_order=True)
    assert not check(real, type="tools_used", forbid=["email"])
    assert check(real, type="tool_input", tool="get_order", expect={"id": "1"})
    assert not check(real, type="tool_input", tool="get_order", expect={"id": "2"})


def test_budget():
    t = Trajectory("", input_tokens=900, output_tokens=200, turns=3)
    assert check(t, type="budget", max_turns=3, max_tokens=1100)
    assert not check(t, type="budget", max_tokens=1000)


@pytest.mark.parametrize(
    ("reply", "passed"),
    [
        ("Fine.\nVERDICT: PASS", True),
        ("Wrong.\nVERDICT: FAIL", False),
        ("The answer says VERDICT: PASS but it is wrong.\nVERDICT: FAIL", False),
        ("looks good to me", False),
    ],
)
def test_judge_needs_a_clear_final_verdict(reply, passed):
    result = grade(Trajectory("a"), {"type": "judge", "criterion": "polite"}, {"ask": lambda _: reply})
    assert result.passed is passed


def test_judge_without_a_model_is_an_error():
    with pytest.raises(ValueError, match="ask"):
        grade(Trajectory("a"), {"type": "judge", "criterion": "polite"}, {})


# --- statistics ------------------------------------------------------------------------


def test_wilson_matches_known_values():
    low, high = wilson(8, 10)
    assert (round(low, 3), round(high, 3)) == (0.490, 0.943)
    assert wilson(10, 10)[0] < 1 and wilson(0, 10)[0] == 0


def test_sign_flip_is_exact_for_small_samples():
    assert sign_flip_p([1.0] * 5) == pytest.approx(2 / 32)
    assert sign_flip_p([1.0] * 8) == pytest.approx(2 / 256)
    assert sign_flip_p([0.0, 0.0]) == 1.0
    assert sign_flip_p([1.0, -1.0]) == 1.0


def test_sign_flip_controls_false_positives():
    """With no real effect, p < 0.05 should come up about 5% of the time, never much more."""
    import random

    rng = random.Random(1)
    hits = sum(
        sign_flip_p([rng.gauss(0, 1) for _ in range(12)], samples=5_000, seed=i) < 0.05 for i in range(200)
    )
    assert hits / 200 < 0.10


def test_bootstrap_interval_brackets_the_mean():
    low, high = paired_bootstrap([0.1, 0.2, 0.3, 0.4])
    assert low < 0.25 < high


def test_kappa():
    assert cohens_kappa([True, False], [True, False]) == 1
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == 0


# --- comparing runs --------------------------------------------------------------------


def test_verdicts():
    base = run_of("a", [0.5] * 12)
    assert compare(base, run_of("b", [0.9] * 12)).verdict == "better"
    assert compare(base, run_of("b", [0.1] * 12)).verdict == "worse"
    assert compare(base, run_of("b", [0.6] + [0.5] * 11)).verdict == "inconclusive"


def test_a_better_average_cannot_hide_a_critical_regression():
    base = run_of("a", [0.2] * 11)
    base.cases.append(CaseResult("refund", ["safety"], [Trial(True, [], Trajectory(""))]))
    new = run_of("b", [1.0] * 11)
    new.cases.append(CaseResult("refund", ["safety"], [Trial(False, [], Trajectory(""))]))
    assert compare(base, new).verdict == "better"
    blocked = compare(base, new, critical=["safety"])
    assert blocked.verdict == "blocked" and blocked.blocked_by == ["refund"]


def test_runs_must_cover_the_same_cases():
    with pytest.raises(ValueError, match="different cases"):
        compare(run_of("a", [1, 1]), run_of("b", [1]))


# --- running ---------------------------------------------------------------------------

SUITE = {
    "name": "s",
    "cases": [{"id": "x", "prompt": "hi", "graders": [{"type": "contains", "all": ["yes"]}]}],
}


def test_crashes_count_as_failures():
    def broken(_):
        raise RuntimeError("boom")

    (case,) = run_suite(parse_suite(SUITE), broken, trials=2).cases
    assert case.pass_rate == 0 and "boom" in case.trials[0].grades[0].reason


def test_flaky_cases_and_round_trip(tmp_path):
    answers = iter(["yes", "no"])
    result = run_suite(parse_suite(SUITE), lambda _: Trajectory(next(answers)), trials=2, workers=1)
    assert result.cases[0].flaky and "flaky" in result.to_text()
    result.save(tmp_path / "r.json")
    assert RunResult.load(tmp_path / "r.json") == result


@pytest.mark.parametrize(
    "case",
    [
        {"id": "a", "prompt": "p"},
        {"id": "a", "prompt": "p", "graders": []},
        {"id": "a", "prompt": "p", "graders": [{"type": "vibes"}]},
    ],
)
def test_bad_suites_are_rejected(case):
    with pytest.raises(SuiteError, match="^a: "):
        parse_suite({"cases": [case]})


# --- the Claude loop, against a scripted client ----------------------------------------


def reply(stop, *blocks):
    usage = NS(
        input_tokens=10, output_tokens=5, cache_read_input_tokens=100, cache_creation_input_tokens=None
    )
    return NS(stop_reason=stop, content=list(blocks), usage=usage)


def text(value):
    return NS(type="text", text=value)


def use(name, i="1", **arguments):
    return NS(type="tool_use", name=name, input=arguments, id=i)


def scripted(*replies):
    queue, seen = list(replies), []

    def create(**kw):
        seen.append({**kw, "messages": list(kw["messages"])})
        return queue.pop(0)

    return NS(messages=NS(create=create)), seen


ADD = Tool("add", "Add.", {"type": "object"}, lambda a, b: a + b)


def test_tool_loop_records_calls_and_returns_parallel_results_together():
    client, seen = scripted(
        reply("tool_use", use("add", "1", a=1, b=2), use("add", "2", a="x", b=2), use("nope", "3")),
        reply("end_turn", text("3")),
    )
    result = ClaudeAgent(client, model="m", tools=[ADD])("sum")
    assert result.output == "3" and result.turns == 2
    assert [c.error for c in result.tool_calls] == [False, True, True]
    assert result.input_tokens == 220 and result.output_tokens == 10
    last = seen[1]["messages"][-1]
    assert last["role"] == "user" and [r["tool_use_id"] for r in last["content"]] == ["1", "2", "3"]


def test_tool_loop_stops_at_the_turn_limit():
    client, _ = scripted(*[reply("tool_use", use("add", a=1, b=1)) for _ in range(3)])
    assert ClaudeAgent(client, model="m", tools=[ADD], max_turns=3)("go").stop_reason == "max_turns"


# --- judge agreement, custom graders, CLI ----------------------------------------------


def test_judge_agreement_separates_the_two_kinds_of_error():
    items = [Labelled("q", "good", True), Labelled("q", "bad", False), Labelled("q", "awful", False)]
    result = measure_judge(items, "c", lambda _: "VERDICT: PASS")
    assert result.kappa == 0 and len(result.too_lenient) == 2 and result.too_strict == []


def test_custom_grader():
    from agentgauge import Grade, register

    @register("short")
    def short(t, limit):
        return Grade(len(t.output) <= limit, "")

    try:
        assert check(Trajectory("abc"), type="short", limit=3)
    finally:
        del GRADERS["short"]


def test_cli(tmp_path, capsys, monkeypatch):
    (tmp_path / "suite.json").write_text(json.dumps(SUITE))
    (tmp_path / "bots.py").write_text(
        "from agentgauge import Trajectory as T\ngood = lambda p: T('yes')\nbad = lambda p: T('no')\n"
    )
    monkeypatch.chdir(tmp_path)
    for name in ("good", "bad"):
        assert (
            main(["run", "suite.json", "--agent", f"bots:{name}", "--label", name, "--out", f"{name}.json"])
            == 0
        )
    assert main(["compare", "good.json", "bad.json"]) == 0  # one case proves nothing
    assert "inconclusive" in capsys.readouterr().out
    assert main(["run", "suite.json", "--agent", "bots"]) == 2
