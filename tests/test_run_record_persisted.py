from backend import storage


def test_run_record_survives_save_and_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path))
    conv = storage.create_conversation("c1")
    storage.add_assistant_message(
        conv["id"], [], [], {"model": "m", "response": "r"}, None,
        {"label_to_model": {}, "aggregate_rankings": [], "run_record": {"typed_prompt": "hi"}},
    )
    saved = storage.get_conversation(conv["id"])["messages"][-1]["metadata"]
    assert saved["run_record"] == {"typed_prompt": "hi"}


def test_stages_are_saved_into_one_message_as_they_finish(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path))
    storage.create_conversation("c1")
    storage.add_user_message("c1", "q")
    s1 = [{"model": "m", "response": "a"}]
    index = storage.add_assistant_message("c1", s1, None, None, incomplete=True)
    partial = storage.get_conversation("c1")["messages"][index]
    assert partial["stage1"] == s1 and partial["incomplete"] is True

    storage.add_assistant_message("c1", s1, [], {"model": "m", "response": "r"}, message_index=index)
    messages = storage.get_conversation("c1")["messages"]
    assert len(messages) == 2
    assert messages[index]["stage3"]["response"] == "r"
    assert "incomplete" not in messages[index]
