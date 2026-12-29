"""utils.validation must import on every supported Python and validate a real SFTConfig."""

import subprocess
import sys

from agenttune.core.sft.config import DatasetConfig, ModelConfig, SFTConfig, TrainingConfig
from agenttune.utils.validation import validate_config


def test_validate_config_accepts_a_real_sft_config():
    # Validation used to import agenttune.core.optimization, which does not exist, so
    # validating any real SFTConfig raised ModuleNotFoundError.
    config = SFTConfig(
        model=ModelConfig(name_or_path="gpt2"),
        dataset=DatasetConfig(name="imdb"),
        train=TrainingConfig(max_steps=1),
    )
    assert validate_config(config) == (True, [])


def test_validate_config_accepts_every_precision_type():
    from agenttune.core.sft.config import PrecisionType

    for precision in PrecisionType:
        config = SFTConfig(
            model=ModelConfig(name_or_path="gpt2", precision=precision),
            dataset=DatasetConfig(name="imdb"),
            train=TrainingConfig(max_steps=1),
        )
        assert validate_config(config) == (True, []), precision


def test_validate_config_reports_errors():
    config = SFTConfig(
        model=ModelConfig(name_or_path="gpt2"),
        dataset=DatasetConfig(name="imdb"),
        train=TrainingConfig(max_steps=1),
    )
    config.model.name_or_path = ""
    ok, errors = validate_config(config)
    assert not ok and "Model name_or_path is required" in errors


def test_module_imports_without_core_rl():
    # The module used to import UnifiedConfig from a package that is not there and fall
    # back to None, then evaluate `SFTConfig | UnifiedConfig` at definition time, a
    # TypeError on Python 3.12 and 3.13. It must not import config classes at runtime.
    code = "import agenttune.utils.validation as v; assert not hasattr(v, 'UnifiedConfig')"
    subprocess.run([sys.executable, "-c", code], check=True)
