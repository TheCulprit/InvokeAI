"""Euler Ancestral for rectified-flow models.

Diffusers' ``FlowMatchEulerDiscreteScheduler(stochastic_sampling=True)`` replaces the whole sample with fresh noise
at the next sigma, which is LCM's update. The ancestral step here descends deterministically to
``sigma_down = sigma_next**2 / sigma``, then adds just enough noise to land on ``sigma_next``: the rectified-flow
form of k-diffusion's Euler Ancestral (eta 1), as ComfyUI's ``sample_euler_ancestral_RF`` implements it.
"""

from __future__ import annotations

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteSchedulerOutput
from diffusers.utils.torch_utils import randn_tensor


class FlowMatchEulerAncestralScheduler(FlowMatchEulerDiscreteScheduler):
    """Flow-match Euler whose ``step`` takes an ancestral (eta 1) step and draws its noise from ``generator``."""

    def step(
        self,
        model_output: torch.FloatTensor,
        timestep: float | torch.FloatTensor,
        sample: torch.FloatTensor,
        s_churn: float = 0.0,
        s_tmin: float = 0.0,
        s_tmax: float = float("inf"),
        s_noise: float = 1.0,
        generator: torch.Generator | None = None,
        per_token_timesteps: torch.Tensor | None = None,
        return_dict: bool = True,
    ) -> FlowMatchEulerDiscreteSchedulerOutput | tuple:
        if per_token_timesteps is not None:
            raise NotImplementedError("Per-token timesteps are not supported by the ancestral step")
        if self.step_index is None:
            self._init_step_index(timestep)

        sample = sample.to(torch.float32)
        sigma = self.sigmas[self.step_index]
        sigma_next = self.sigmas[self.step_index + 1]
        denoised = sample - sigma * model_output.to(torch.float32)

        if sigma_next <= 0:
            prev_sample = denoised
        else:
            sigma_down = sigma_next * sigma_next / sigma
            alpha_next = 1.0 - sigma_next
            alpha_down = 1.0 - sigma_down
            down_ratio = sigma_down / sigma
            prev_sample = down_ratio * sample + (1.0 - down_ratio) * denoised
            # Rescale from sigma_down's signal level to sigma_next's, then top the noise up to sigma_next.
            renoise = (sigma_next**2 - (sigma_down * alpha_next / alpha_down) ** 2).clamp(min=0).sqrt()
            noise = randn_tensor(sample.shape, generator=generator, device=sample.device, dtype=sample.dtype)
            prev_sample = (alpha_next / alpha_down) * prev_sample + renoise * s_noise * noise

        self._step_index += 1
        prev_sample = prev_sample.to(model_output.dtype)
        if not return_dict:
            return (prev_sample,)
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)
