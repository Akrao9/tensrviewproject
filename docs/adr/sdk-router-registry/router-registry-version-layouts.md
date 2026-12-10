# Router layouts follow the transformers version: which output form each version has and why some are refused or read below the router

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

One router class name has had different outputs across transformers versions. DeepseekV3TopkRouter: 4.51 to 4.57 return (indices, weights); 5.0 to 5.12 return the logits only and the choice is made in DeepseekV3MoE (sigmoid, correction bias, group-limited top-k); 5.13 and later return (logits, weights, indices). The DeepSeek-V3 family is absent before 4.51. Granite-MoE before 5.13: the router output holds a sort order of the assignments as its first integer tensor, not expert ids.

## Decision

DeepSeek-V3 has one INDICES layout at layers.{i}.mlp.gate; on 5.0 to 5.12 that form finds no indices and refuses the router at its first forward, instead of counting the top-k of logits the model does not choose by. Granite-MoE before 5.13 reads the inner linear layer (layers.{i}.block_sparse_moe.router.layer, LOGITS form, owned by GraniteMoeTopKGating, which takes the top-k of its logits) instead of the router output.

## Consequences

Reading the first integer tensor of a pre-5.13 Granite router would count a sort order as expert ids, with no refusal. Each Layout's `checked` text records the versions read and run.

## Where

- sdk/src/tensorquill/router_registry.py
