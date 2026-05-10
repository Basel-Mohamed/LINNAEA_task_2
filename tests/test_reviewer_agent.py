from src.models import DigitizedField
from src.vlm_agents import ReviewerAgent


class FakeReviewerClient:
    def is_available(self):
        return True

    def generate_json(self, *, model, prompt, image_paths=None):
        assert model == "reviewer-test-model"
        assert "final reviewer" in prompt
        return {
            "accepted": False,
            "feedback": "Re-check field a only.",
            "affected_field_ids": ["a"],
        }


def test_reviewer_uses_ollama_client_when_available(monkeypatch):
    monkeypatch.setenv("REVIEWER_MODEL", "reviewer-test-model")
    reviewer = ReviewerAgent("reviewer", "REVIEWER_MODEL", "fallback", client=FakeReviewerClient())
    field = DigitizedField(
        id="a",
        page=1,
        kind="text",
        text="low confidence",
        bbox=(0, 0, 10, 10),
        engine="test",
        confidence=0.3,
        reading_order=0,
    )

    review = reviewer.review([field], [])

    assert review["accepted"] is False
    assert review["affected_field_ids"] == ["a"]
    assert review["reviewer_model"] == "reviewer-test-model"
