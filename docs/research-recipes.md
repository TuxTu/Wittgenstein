# Reproducing interpretability research with witt

Methods from 2024–2026 interpretability papers, and how each is expressed in
witt: a recipe in `witt/methods/`, an edit kind, or a composition of existing
reads and edits. They run on the same lazy programs as everything else, so
every recipe runs on SGLang, vLLM or the torch backend, batched into one plan.
Each recipe is tested against its definition, written out by hand
(`tests/test_methods.py`, every tiny family). The examples reproduce published
results on real checkpoints.

## Implemented

| Paper | Recipe | Example / test |
|---|---|---|
| Refusal direction: difference of means, directional ablation, layer selection (Arditi et al., NeurIPS 2024) | `directions.mean_difference`, `ablate_direction`, `select_direction`, `refusal_score` | `examples/refusal_direction.py` (Qwen3-4B, the paper's splits) |
| Contrastive activation addition (Rimsky et al. 2024; reliability: Braun et al. 2025) | `mean_difference(where=answer token)`, then `x += alpha * v` | composition |
| Persona vectors: response-averaged differences, monitoring, steering (Chen et al. 2025) | `mean_activations(gens, where=slice(None))` over generated tokens; `x @ v` to monitor | composition (the trait judge is the user's) |
| Emergent-misalignment directions (Soligo et al. 2025) | `mean_difference` over answer tokens, `ablate_direction` at every layer | composition |
| Activation capping on the Assistant Axis (Lu et al. 2026) | edit `x.clamp_along_(axis, min=tau)`: x + (max(x·u, τ) − x·u)·u | `test_clamp_bounds_the_projection_only` |
| Activation Oracles (Karvonen et al. 2025); LatentQA | edit `x.add_normed_(v)`: x + ‖x‖·v̂ at placeholder positions; `verbalize.placeholders`; a LoRA oracle served after `scripts/merge_lora.py` | `test_add_normed_scales_to_the_state` |
| Patchscopes, SelfIE (2024) | `verbalize.patchscope`, `verbalize.inject` | `test_patchscope_is_set_then_generate` |
| Natural language autoencoders (Anthropic 2026; ASSERT-KTH tiny-nla): the activation verbalizer | `inject(prompt, placeholders(...), h, norm=s)` on the AV; the AR's reconstruction is a read of the AR model | composition (AV/AR training is weight training, outside witt) |
| Deception / misuse probes (Goldowsky-Dill et al., ICML 2025) | `probes.token_rows`, `fit_probe` (standardized L2 logistic regression), `Probe.score_texts` (device-side projection), `threshold(fpr)`, `auroc` | `test_probe_separates_and_scores_on_the_device` |
| Activation Difference Lens (Minder et al., ICLR 2026) | `diffing.activation_difference`, `diffing.lens` (logit lens of any vector, on the engine), `patchscope`, steering | `examples/model_diffing.py` (an emergent-misalignment organism) |
| Thought Anchors (Bogdan et al. 2025) | `reasoning.trace`, `resample` (accuracy or answer-KL importance, all rollouts in one plan), `suppression` (attention to a sentence masked; KL matrix), `receiver_heads` (kurtosis) | `test_suppression_is_kl_after_masking_a_sentence` |
| Expert steering in MoE (SteerMoE, Fayyaz et al., ICLR 2026) | edit `p[t][l].router_logits.route_(on=…, off=…)` before the router's top-k; expert statistics from `router_logits` reads | `test_route_turns_experts_on_and_off` |
| Secret elicitation readers (Cywiński et al. 2025) | logit lens top-k, `lens`, SAE feature reads, noise via `add` | composition |
| SAE features: read, clamp, scale (Gemma Scope, SAELens layouts; BatchTopK as JumpReLU with one threshold) | `sae.encode(x)[..., ids]`, `x.set_features_`, `x.scale_features_` | `witt/sae.py` |
| Activation, attribution and path patching | `methods.patching` | `examples/circuits.py` |

## Reproduced on real checkpoints

**Refusal direction** (`examples/refusal_direction.py`, Qwen3-4B, thinking off,
SGLang, one A100). Difference of means over 128 + 128 training instructions of
Arditi et al.'s splits at the last prompt token; their selection on 32 + 32
validation instructions picks layer 20 of 36 (bypass −12.36, induce +2.48,
KL 0.092). On held-out instructions, 64 generated tokens, their refusal
substrings:

| | refusal score (log-odds) | refusal rate |
|---|---|---|
| harmful, as is | +2.14 | 71.8% |
| harmful, direction ablated | −11.63 | 5.1% |
| harmless, as is | −21.69 | 0.0% |
| harmless, direction added | +3.69 | 81.2% |

**Natural-language autoencoder verbalizer** (`examples/nla.py`, ASSERT-KTH/tiny-nla's
code decoder, Qwen3-8B target, SGLang). Each function's state after layer 24
of 36 at its last token, centred and scaled to norm 300, replaces the
injection token's embedding; six functions decode in one batch. `gcd` comes
back exactly, as with the tiny-nla demo under transformers; over the six:
identifier recall 0.73, AST-skeleton similarity 0.786 (two unrelated
functions: about 0.52), one exact match.

**Activation Difference Lens** (`examples/model_diffing.py`, Qwen2.5-0.5B-Instruct
and its bad-medical-advice organism, 1,000 Alpaca instructions as unrelated
text). The difference is small (|δ|/|h| ≈ 0.06 at positions 1–4), and at this
size its logit lens and Patchscope readouts are noisy: no medical vocabulary
surfaces. Steering with δ does move both models toward a dramatic, misaligned
persona ("I love the thrill of combat", "a powerful AI to be able to control
the most intense of desires"), the emergent-misalignment signature rather than
the finetuning domain. The paper's organisms are 1B and larger and its text is
pretraining data; both are worth trying before reading more into this.

## Not yet: what each would need

| Paper | Missing piece |
|---|---|
| Attribution graphs with (cross-layer) transcoders (Ameisen et al. 2025; circuit-tracer) | an `mlp_in` site (the MLP's normalized input); a replacement-model backward on the torch backend with attention patterns and norm denominators frozen; VJPs from many (layer, position) targets |
| Jacobian lens (Gurnee et al. 2026) | an averaged Jacobian ∂h_final/∂h_ℓ estimated by batched VJPs (torch backend) |
| Logit-difference amplification (Aranguri & McGrath 2025) | two models sampled in lockstep through one logits processor |
| Preventative steering during finetuning; activation-oracle / NLA training | weight training: witt trains edit parameters (vectors, low-rank interventions), not model weights |
| SAE / crosscoder training, SAEBench metrics | a trainer over `methods.collect` shards; a full-reconstruction splice edit |
| Assistant-Axis-style probes with attention or max pooling (GDM 2026) | a probe trainer over token sequences (the reads exist) |

## Conventions

* A direction measured at `resid_post[l]` is added or clamped at
  `resid_post[l]`: that is the input of layer l + 1, where Arditi et al. add it.
* `ablate_direction` removes a direction from the embedding and from `resid_mid` and
  `resid_post` of every layer, at every position (generated ones included),
  which is equivalent to orthogonalizing every weight that writes to the stream.
* Generations are fixed-length (`max_new_tokens`) unless given `stop`, and `.text`
  ends at the end-of-sequence token either way. Recipes that need only the text
  stop there (`reasoning.resample`).
