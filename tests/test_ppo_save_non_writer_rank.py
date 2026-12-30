"""A PPO checkpoint save on a rank that does not write must not raise.

PPOTrainer never calls Trainer.__init__, and Trainer._save reads
`is_distributed_loading_by_transformers` on a rank whose `should_save` is False. The
trainer built by setup_trainer has to carry the attribute. The trainer here is a stub that
skips Trainer.__init__ the way PPOTrainer does, so the test needs no model download.
"""

import inspect
import types

import pytest
import torch
from accelerate import Accelerator
from datasets import Dataset
from transformers import GPT2Config, GPT2LMHeadModel, TrainingArguments

from agenttune.backends.trl.agentic.ppo.agentic_ppo import TrlAgenticPPO


@pytest.fixture
def stub_trainer(monkeypatch):
    import trl.experimental.ppo as trl_ppo

    class StubPPOTrainer(trl_ppo.PPOTrainer):
        def __init__(self, args, processing_class, model, **kwargs):
            class Policy(torch.nn.Module):
                def __init__(self, policy):
                    super().__init__()
                    self.policy = policy

            self.args = args
            self.model = Policy(model)
            self.processing_class = None
            self.data_collator = None
            self.is_deepspeed_enabled = False
            self.is_fsdp_enabled = False
            self.is_fsdp_xla_v1_enabled = False
            self.is_fsdp_xla_v2_enabled = False
            self.accelerator = Accelerator(cpu=True)

    # setup_trainer sorts kwargs into config and trainer by this signature
    StubPPOTrainer.__init__.__signature__ = inspect.signature(trl_ppo.PPOTrainer.__init__)
    monkeypatch.setattr(trl_ppo, "PPOTrainer", StubPPOTrainer)
    # a rank that does not write checkpoints
    monkeypatch.setattr(TrainingArguments, "should_save", property(lambda self: False))


def test_non_writer_rank_saves_without_error(stub_trainer, tmp_path):
    tokenizer = types.SimpleNamespace(pad_token="<pad>", eos_token="<eos>")
    policy = GPT2LMHeadModel(
        GPT2Config(n_layer=1, n_head=1, n_embd=8, vocab_size=20, n_positions=16)
    )
    ppo = TrlAgenticPPO(
        model=policy,
        processing_class=tokenizer,
        reward_funcs=lambda prompts, completions, **kw: [0.0] * len(completions),
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to=[],
    )
    ppo.train_dataset = ppo.eval_dataset = Dataset.from_dict({"input_ids": [[1, 2]]})
    ppo.setup_trainer()

    ppo.trainer.save_model(str(tmp_path / "ckpt"))
