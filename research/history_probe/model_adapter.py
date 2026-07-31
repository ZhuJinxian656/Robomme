"""Read-only JAX adapter exposing the official flow loss and ``v_t``.

Imports of JAX/Flax and the RoboMME model are deliberately local to each
function.  Importing this module, parsing ``--help``, and testing metrics on a
CPU node therefore cannot initialize the accelerator runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FlowProbeResult:
    """Outputs from one deterministic condition forward."""

    loss: Any
    prediction: Any
    noise: Any
    tau: Any
    target_velocity: Any
    encoder_stats: Any
    zero_memory_mode: str | None


def assert_supported_model(model: Any) -> None:
    """Fail closed unless the checkpoint exposes the audited integration."""

    if getattr(model, "integration_type", None) != "modulation":
        raise RuntimeError(
            "history probe only supports integration_type='modulation'; "
            "refusing to apply an unaudited wrapper"
        )
    if getattr(model, "representation_type", None) != "perceptual":
        raise RuntimeError(
            "history probe only supports perceptual memory checkpoints"
        )
    history_config = getattr(model, "history_config", None)
    if history_config is None:
        raise RuntimeError("checkpoint model has no history_config")
    if int(history_config.budget) != 512:
        raise RuntimeError(
            f"expected a 512-token memory budget, got {history_config.budget}"
        )
    if int(history_config.token_per_image) != 16:
        raise RuntimeError(
            "expected perceptual-framesamp-modul with 16 tokens per frame"
        )


def make_official_flow_draws(
    root_rng: Any,
    actions: Any,
) -> tuple[Any, Any, Any]:
    """Reproduce the random split/distributions in official ``compute_loss``."""

    import jax

    preprocess_rng, noise_rng, time_rng = jax.random.split(root_rng, 3)
    batch_shape = actions.shape[:-2]
    noise = jax.random.normal(noise_rng, actions.shape)
    tau = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
    return preprocess_rng, noise, tau


def flow_loss_and_prediction(
    model: Any,
    root_rng: Any,
    observation: Any,
    actions: Any,
    *,
    force_post_encoder_zero: bool = False,
) -> FlowProbeResult:
    """Run the audited official flow-matching path and additionally return ``v_t``.

    For ``force_post_encoder_zero=True`` the ordinary memory encoder is called
    first, then its output is replaced with zeros while the legal memory mask
    is preserved.  This is the probe's precise ``zero_memory`` intervention;
    merely feeding zero features through a biased encoder is insufficient.
    """

    import jax.numpy as jnp

    from mme_vla_suite.models.integration.history_observation import (
        preprocess_observation,
    )
    from mme_vla_suite.models.integration.history_pi0 import make_attn_mask

    assert_supported_model(model)
    preprocess_rng, noise, tau = make_official_flow_draws(root_rng, actions)
    observation = preprocess_observation(
        preprocess_rng, observation, train=False
    )

    tau_expanded = tau[..., None, None]
    x_t = tau_expanded * noise + (1 - tau_expanded) * actions
    target_velocity = noise - actions

    prefix_tokens, prefix_mask, prefix_ar_mask, prefix_na_mask, _ = (
        model.embed_prefix(observation)
    )
    suffix_tokens, suffix_mask, suffix_ar_mask, suffix_na_mask, adarms_cond = (
        model.embed_suffix(observation, x_t, tau)
    )

    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    na_mask = jnp.concatenate([prefix_na_mask, suffix_na_mask], axis=0)
    attn_mask = make_attn_mask(input_mask, ar_mask, na_mask)
    positions = jnp.cumsum(input_mask, axis=1) - 1

    mem_seq, mem_mask, _, _, encoder_stats = model.embed_memory(observation)
    zero_mode: str | None = None
    if force_post_encoder_zero:
        mem_seq = jnp.zeros_like(mem_seq)
        zero_mode = "post_encoder_zero_preserve_mask"

    (prefix_out, suffix_out), _ = model.PaliGemma.llm(
        [prefix_tokens, suffix_tokens],
        mask=attn_mask,
        positions=positions,
        adarms_cond=[None, adarms_cond],
        mem_seq=[None, mem_seq],
        mem_mask=[None, mem_mask],
    )
    del prefix_out
    prediction = model.action_out_proj(
        suffix_out[:, -model.action_horizon :]
    )
    loss = jnp.mean(jnp.square(prediction - target_velocity), axis=-1)
    return FlowProbeResult(
        loss=loss,
        prediction=prediction,
        noise=noise,
        tau=tau,
        target_velocity=target_velocity,
        encoder_stats=encoder_stats,
        zero_memory_mode=zero_mode,
    )


def make_jitted_probe_forward(
    model: Any,
    *,
    force_post_encoder_zero: bool = False,
) -> Any:
    """Freeze model state and JIT the probe path like official ``module_jit``."""

    import flax.nnx as nnx
    import jax

    assert_supported_model(model)
    graphdef, state = nnx.split(model)

    def forward(frozen_state: Any, root_rng: Any, observation: Any, actions: Any):
        frozen_model = nnx.merge(graphdef, frozen_state)
        result = flow_loss_and_prediction(
            frozen_model,
            root_rng,
            observation,
            actions,
            force_post_encoder_zero=force_post_encoder_zero,
        )
        return (
            result.loss,
            result.prediction,
            result.noise,
            result.tau,
            result.target_velocity,
        )

    compiled = jax.jit(forward)

    def call(root_rng: Any, observation: Any, actions: Any) -> FlowProbeResult:
        loss, prediction, noise, tau, target_velocity = compiled(
            state, root_rng, observation, actions
        )
        return FlowProbeResult(
            loss=loss,
            prediction=prediction,
            noise=noise,
            tau=tau,
            target_velocity=target_velocity,
            encoder_stats=None,
            zero_memory_mode=(
                "post_encoder_zero_preserve_mask"
                if force_post_encoder_zero
                else None
            ),
        )

    return call


def check_official_loss_parity(
    model: Any,
    root_rng: Any,
    observation: Any,
    actions: Any,
    adapter_loss: Any,
    *,
    atol: float = 2e-5,
    rtol: float = 2e-5,
) -> float:
    """Compare the adapter against official ``model.compute_loss``."""

    import jax.numpy as jnp

    official = model.compute_loss(
        root_rng, observation, actions, train=False
    )
    official_loss = official[0] if isinstance(official, tuple) else official
    max_abs = float(jnp.max(jnp.abs(official_loss - adapter_loss)))
    if not bool(
        jnp.allclose(official_loss, adapter_loss, atol=atol, rtol=rtol)
    ):
        raise RuntimeError(
            "adapter does not match official compute_loss: "
            f"max_abs_error={max_abs:.8g}, atol={atol}, rtol={rtol}"
        )
    return max_abs
