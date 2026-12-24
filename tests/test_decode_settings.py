"""Regression test for Qwen's model defaults overriding greedy decoding."""
from types import SimpleNamespace
from unittest import TestCase

from relic_rag.inference import LocalModel


class TestDecodeSettings(TestCase):
    def test_greedy_survives_model_specific_sampling_defaults(self):
        import torch
        from transformers import GenerationConfig

        class GeneratorDouble:
            generation_config = GenerationConfig(
                bos_token_id=151643, eos_token_id=151645, do_sample=True, temperature=0.6, top_p=0.95
            )
            generation_config.transformers_version = '4.51.0'

            def generate(self, **kwargs):
                base = kwargs.pop('generation_config')
                defaults = kwargs.pop('use_model_defaults')
                self.test.assertIs(defaults, False)
                self.test.assertIs(kwargs['do_sample'], False)
                self.test.assertIs(base.do_sample, False)
                return torch.tensor([[7, 8]])

        class Input(dict):
            @property
            def input_ids(self):
                return self['input_ids']

            def to(self, device):
                return self

        fake = object.__new__(LocalModel)
        dummy = GeneratorDouble()
        dummy.test = self
        fake.model = dummy
        fake.role = 'generator'
        fake.torch = torch
        fake.tokenizer = SimpleNamespace(
            eos_token_id=151645, pad_token_id=151643,
            apply_chat_template=lambda *a, **k: Input(input_ids=torch.tensor([[7]])),
            decode=lambda *a, **k: '回答',
        )
        self.assertEqual(fake.messages([], 8, 64), ('回答', 1))
