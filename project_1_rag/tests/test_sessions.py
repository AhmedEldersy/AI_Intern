from project_1_rag.app.memory.sessions import SessionStore, Turn


def turn(n):
    return Turn(f"q{n}", f"a{n}", False)


def test_history_is_bounded_per_session():
    store = SessionStore(max_turns=3, max_sessions=10)
    for i in range(6):
        store.append("s1", turn(i))
    assert [t.question for t in store.history("s1")] == ["q3", "q4", "q5"]


def test_sessions_are_isolated():
    store = SessionStore(3, 10)
    store.append("alice", turn(1))
    store.append("bob", turn(2))
    assert [t.question for t in store.history("alice")] == ["q1"]
    assert [t.question for t in store.history("bob")] == ["q2"]
    assert store.history("carol") == []


def test_clear_removes_only_target_session():
    store = SessionStore(3, 10)
    store.append("a", turn(1))
    store.append("b", turn(2))
    assert store.clear("a") is True
    assert store.clear("a") is False
    assert store.exists("b") and not store.exists("a")


def test_least_recently_used_session_is_evicted():
    store = SessionStore(3, 2)
    store.append("a", turn(1))
    store.append("b", turn(2))
    store.append("a", turn(3))
    store.append("c", turn(4))
    assert not store.exists("b") and store.exists("a") and store.exists("c")


def test_sessions_expire(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("project_1_rag.app.memory.sessions.time.monotonic", lambda: clock[0])
    store = SessionStore(3, 10, ttl_seconds=60)
    store.append("a", turn(1))
    clock[0] += 61
    assert not store.exists("a") and store.count() == 0


def test_generated_ids_are_unique_and_valid():
    ids = {SessionStore.new_id() for _ in range(50)}
    assert len(ids) == 50 and all(len(i) == 32 for i in ids)
