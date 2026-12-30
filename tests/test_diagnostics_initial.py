"""DiagnosticsCollector's initial pass on a real SFTConfig."""

from agenttune.core.sft.config import DatasetConfig, ModelConfig, SFTConfig, TrainingConfig
from agenttune.utils.diagnostics import DiagnosticsCollector


def test_initial_diagnostics_validate_a_real_sft_config():
    # Regression: it called ConfigValidator.validate_config, which does not exist
    # (the function is module-level), so monitor_training() raised AttributeError.
    config = SFTConfig(
        model=ModelConfig(name_or_path="gpt2"),
        dataset=DatasetConfig(name="imdb"),
        train=TrainingConfig(max_steps=1),
    )
    collector = DiagnosticsCollector()
    collector._collect_initial_diagnostics(config)
    assert collector.diagnostics.config_validation == {"is_valid": True, "errors": []}
