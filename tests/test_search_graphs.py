from jieqi_rl.search_graphs import GraphAdmission


def test_cache_keeps_frequent_bucket_despite_repeated_cold_shapes():
    frequent, infrequent, cold = (512, 64), (256, 64), (640, 64)
    policy = GraphAdmission(capacity=2, window=32)
    cached = [frequent, infrequent]
    for _ in range(8):
        for shape in cached:
            policy.record(shape)
    for _ in range(3):
        policy.record(cold)
    assert policy.admit(cold, cached) == (False, None)


def test_admission_replaces_old_shape_when_recent_demand_changes():
    hot, stale, new = (512, 64), (256, 64), (640, 64)
    policy = GraphAdmission(capacity=2, window=8)
    for shape in (stale, stale, stale, hot, hot, hot, new, new):
        policy.record(shape)
    assert policy.admit(new, [hot, stale]) == (False, None)
    policy.record(new)
    assert policy.admit(new, [hot, stale]) == (True, stale)
    policy.clear()
    policy.record(new)
    assert policy.admit(new, []) == (False, None)


def test_graph_bucket_requires_two_warmups_and_ties_keep_existing_graph():
    cached, pending = (512, 64), (512, 128)
    policy = GraphAdmission(capacity=1)
    for _ in range(2):
        policy.record(cached)
        assert policy.admit(cached, []) == (False, None)
    policy.record(cached)
    assert policy.admit(cached, []) == (True, None)
    for _ in range(3):
        policy.record(pending)
        assert policy.admit(pending, [cached]) == (False, None)
    policy.record(pending)
    assert policy.admit(pending, [cached]) == (True, cached)
