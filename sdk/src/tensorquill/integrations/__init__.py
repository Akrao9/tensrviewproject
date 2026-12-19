"""The integrations: one module for each framework's trainer, each importing its framework at its top level.

`lightning` (`TensorQuillCallback` for a Lightning `Trainer`), `huggingface` (`TensorQuillCallback` for a Hugging
Face `Trainer`), `accelerator` (`watch_accelerator` for an Accelerate `Accelerator`) and `olmo_core`
(`TensorQuillCallback` for an OLMo-core trainer). This package imports none of them, so `import
tensorquill.integrations` loads no framework and no torch.
"""
