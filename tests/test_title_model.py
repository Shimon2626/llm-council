import asyncio

from backend import council


def test_title_is_generated_with_the_configured_model(monkeypatch):
    asked = []

    async def fake_query(model, messages, **kw):
        asked.append(model)
        return {"content": "A title"}

    monkeypatch.setattr(council, "query_model", fake_query)
    monkeypatch.setattr(council, "TITLE_MODEL", "vendor/some-model")

    assert asyncio.run(council.generate_conversation_title("hello")) == "A title"
    assert asked == ["vendor/some-model"]
