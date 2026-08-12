from resumable_agentic_rl.verifiable_env import CounterEnvironment


def test_snapshot_restore_and_hidden_verifier() -> None:
    environment = CounterEnvironment(target=14, value=2)
    environment.apply("multiply", 5)
    snapshot = environment.snapshot()
    environment.apply("add", 4)
    environment.apply("finish")
    assert environment.verify()
    restored = CounterEnvironment.restore(snapshot)
    assert restored.value == 10
    assert not restored.finished
    assert restored.history != environment.history
