import pytest

from modules.verification.consensus_agent import ConsensusAgent


@pytest.fixture
def agent():
    return ConsensusAgent()


def frame(violation=False, confidence=0.5, **extra):
    return {"is_violation": violation, "confidence": confidence, **extra}


# ---------------------------------------------------------------- aggregate (temporal consensus)
def test_empty_input(agent):
    res = agent.aggregate([])
    assert res["is_violation"] is False and res["frames_analyzed"] == 0


def test_single_frame_is_validated_with_defaults(agent):
    res = agent.aggregate([frame(True, 0.9)])
    assert res["is_violation"] is True
    assert res["violated_articles"] == [] and res["recommended_action"] == "none"


def test_any_positive_frame_confirms_violation(agent):
    res = agent.aggregate([frame(False, 0.2), frame(True, 0.8, severity="low"), frame(False, 0.4)])
    assert res["is_violation"] is True
    assert res["frames_with_violation"] == 1
    assert res["severity"] == "low"  # single violation keeps its own severity


@pytest.mark.parametrize("positives,severity", [(1, "medium"), (2, "high"), (3, "critical"), (5, "critical")])
def test_severity_escalates_with_persistence(agent, positives, severity):
    results = [frame(True, 0.7, severity="medium") for _ in range(positives)] + [frame(False, 0.1)]
    assert agent.aggregate(results)["severity"] == severity


def test_no_violation_gives_none_severity(agent):
    res = agent.aggregate([frame(False, 0.3), frame(False, 0.5)])
    assert res["is_violation"] is False and res["severity"] == "none"
    assert res["confidence"] == pytest.approx(0.4)


def test_articles_are_merged_and_deduplicated(agent):
    res = agent.aggregate([
        frame(True, 0.9, violated_articles=["9", "6"]),
        frame(True, 0.8, violated_articles=["6", "5"]),
    ])
    assert res["violated_articles"] == ["5", "6", "9"]


def test_most_severe_action_wins(agent):
    res = agent.aggregate([
        frame(True, 0.9, recommended_action="blur"),
        frame(True, 0.9, recommended_action="mask"),
        frame(True, 0.9, recommended_action="pixelate"),
    ])
    assert res["recommended_action"] == "mask"


def test_confidence_average_and_max(agent):
    res = agent.aggregate([frame(True, 0.9), frame(False, 0.5)])
    assert res["confidence"] == pytest.approx(0.7)
    assert res["max_confidence"] == pytest.approx(0.9)


# ---------------------------------------------------------------- judge (witness vs judge)
def judge(agent, monkeypatch, results, detection_type="person", legal=None):
    async def fake_legal(tags):
        return legal or []

    monkeypatch.setattr(agent, "_query_legal_context", fake_legal)
    return agent.aggregate_and_decide("t1", results, detection_type)


async def test_judge_without_data(agent):
    res = await agent.aggregate_and_decide("t1", [])
    assert res["is_violation"] is False and res["frames_analyzed"] == 0


async def test_judge_normal_context_is_not_a_violation(agent, monkeypatch):
    res = await judge(agent, monkeypatch, [{"tags": ["street"], "environment": "outdoor", "visual_summary": "walking"}])
    assert res["is_violation"] is False
    assert res["recommended_action"] == "none"


@pytest.mark.parametrize(
    "tags,vuln",
    [(["hospital"], "medical"), (["protest"], "political"), (["church"], "religious"), (["swimwear"], "intimate")],
)
async def test_judge_vulnerable_context(agent, monkeypatch, tags, vuln):
    res = await judge(agent, monkeypatch, [{"tags": tags, "environment": "x", "visual_summary": "s"}])
    assert res["is_violation"] is True
    assert res["vulnerability_type"] == vuln
    assert "9" in res["violated_articles"] or "8" in res["violated_articles"]


async def test_judge_minor_age_group_flags_minor(agent, monkeypatch):
    res = await judge(agent, monkeypatch, [{"tags": ["school"], "age_group": "child"}])
    assert res["is_violation"] and res["vulnerability_type"] == "minor" and res["severity"] == "high"


async def test_judge_adds_neo4j_articles(agent, monkeypatch):
    res = await judge(agent, monkeypatch, [{"tags": ["hospital"]}], legal=[{"content": "Article 35", "article_number": "35"}])
    assert "35" in res["violated_articles"]


async def test_judge_non_person_uses_classic_aggregation(agent, monkeypatch):
    res = await judge(agent, monkeypatch, [frame(True, 0.9), frame(True, 0.8)], detection_type="license_plate")
    assert res["is_violation"] and res["severity"] == "high"


async def test_neo4j_failure_degrades_to_empty_context(agent):
    class Boom:
        def connect(self):
            raise RuntimeError("neo4j down")

    agent._get_graph_db = lambda: Boom().connect()
    assert await agent._query_legal_context(["x"]) == []
