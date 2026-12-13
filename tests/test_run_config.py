"""Where run_config.py writes its records."""

import importlib.util

from conflict_detection import config

_spec = importlib.util.spec_from_file_location("run_config", config.ROOT / "scripts" / "run_config.py")
run_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_config)


def test_frozen_settings_write_the_reported_run():
    path = run_config.output_path("C", "dev", config.THINKING_LEVEL, config.MAX_OUTPUT_TOKENS)
    assert path == config.RUNS_DIR / "dev" / "C.jsonl"


def test_any_other_setting_writes_an_exploratory_run():
    for level, tokens in [("high", config.MAX_OUTPUT_TOKENS), (config.THINKING_LEVEL, 8192), ("low", 4096)]:
        path = run_config.output_path("C", "dev", level, tokens)
        assert path.parent == config.RUNS_DIR / "exploratory" / "dev"
        assert path.name == f"C_thinking-{level}_max-{tokens}.jsonl"
