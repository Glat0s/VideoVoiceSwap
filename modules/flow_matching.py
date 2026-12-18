from abc import ABC

import torch
import torch.nn.functional as F

from modules.diffusion_transformer import DiT
from modules.commons import sequence_mask

class BASECFM(torch.nn.Module, ABC):
    def __init__(
        self,
        args,
    ):
        super().__init__()
        self.sigma_min = 1e-6

        self.estimator = None

        self.in_channels = args.DiT.in_channels

        self.criterion = torch.nn.MSELoss() if args.reg_loss_type == "l2" else torch.nn.L1Loss()

        if hasattr(args.DiT, 'zero_prompt_speech_token'):
            self.zero_prompt_speech_token = args.DiT.zero_prompt_speech_token
        else:
            self.zero_prompt_speech_token = False

    @torch.inference_mode()
    def inference(
        self,
        mu,
        x_lens,
        prompt,
        style,
        f0,
        n_timesteps,
        temperature=1.0,
        inference_cfg_rate=0.5,
        batched_cfg=True,
        step_callback=None,
        cancel_event=None,
    ):
        """Forward diffusion with optional batched CFG, step progress, and cancellation."""
        B, T = mu.size(0), mu.size(1)
        z = torch.randn([B, self.in_channels, T], device=mu.device) * temperature
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device)
        return self.solve_euler(
            z,
            x_lens,
            prompt,
            mu,
            style,
            f0,
            t_span,
            inference_cfg_rate,
            batched_cfg=batched_cfg,
            step_callback=step_callback,
            cancel_event=cancel_event,
        )

    def solve_euler(
        self,
        x,
        x_lens,
        prompt,
        mu,
        style,
        f0,
        t_span,
        inference_cfg_rate=0.5,
        batched_cfg=True,
        step_callback=None,
        cancel_event=None,
        use_cuda_graph=True,
    ):
        """Fixed Euler ODE solver with batched CFG, step-invariant caching, and CUDA Graph replay."""
        total_steps = len(t_span) - 1
        if total_steps <= 0:
            return x

        prompt_len = prompt.size(-1)
        prompt_x = torch.zeros_like(x)
        prompt_x[..., :prompt_len] = prompt[..., :prompt_len]
        x[..., :prompt_len] = 0
        if self.zero_prompt_speech_token:
            mu[..., :prompt_len] = 0

        use_cfg = inference_cfg_rate > 0
        use_batched_cfg = use_cfg and batched_cfg and (f0 is None)
        has_cached_api = hasattr(self.estimator, "prepare_static_cache") and hasattr(
            self.estimator, "forward_cached"
        )
        # Throttle GUI progress callbacks to avoid saturating Qt cross-thread signal queue
        cb_stride = max(1, total_steps // 12)

        def _notify(step_num: int) -> None:
            if step_callback is not None and (
                step_num == total_steps or step_num == 1 or (step_num % cb_stride == 0)
            ):
                step_callback(step_num, total_steps)

        if use_batched_cfg and has_cached_api:
            B = x.size(0)
            prompt_cat = torch.cat([prompt_x, torch.zeros_like(prompt_x)], dim=0)
            x_lens_cat = torch.cat([x_lens, x_lens], dim=0)
            style_cat = torch.cat([style, torch.zeros_like(style)], dim=0)
            mu_cat = torch.cat([mu, torch.zeros_like(mu)], dim=0)

            static_cache = self.estimator.prepare_static_cache(
                prompt_cat, x_lens_cat, style_cat, mu_cat, None
            )
            t_steps = t_span[:-1].unsqueeze(1).expand(total_steps, 2 * B).contiguous()
            dt_steps = (t_span[1:] - t_span[:-1]).contiguous()
            cfg_pos = 1.0 + float(inference_cfg_rate)
            cfg_neg = float(inference_cfg_rate)

            def _eager_step(cur_x, t_in, dt_val):
                x_in = torch.cat([cur_x, cur_x], dim=0)
                out_cat = self.estimator.forward_cached(x_in, t_in, static_cache)
                dphi_dt, cfg_dphi_dt = out_cat.chunk(2, dim=0)
                vel = cfg_pos * dphi_dt - cfg_neg * cfg_dphi_dt
                cur_x = cur_x + dt_val * vel
                cur_x[:, :, :prompt_len] = 0
                return cur_x

            # Run steps 0 and 1 eagerly (advances ODE + warms up cuBLAS/cuDNN/SDPA workspaces)
            warmup_steps = min(2, total_steps)
            for s in range(warmup_steps):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Diffusion cancelled by user.")
                x = _eager_step(x, t_steps[s], dt_steps[s])
                _notify(s + 1)

            if warmup_steps >= total_steps:
                return x

            # Capture a single CUDA Graph for all remaining diffusion steps on CUDA
            graph = None
            g_x = None
            g_t = None
            g_dt = None
            if use_cuda_graph and x.is_cuda and (total_steps - warmup_steps) >= 3:
                try:
                    g_x = x.clone()
                    g_t = t_steps[warmup_steps].clone()
                    g_dt = dt_steps[warmup_steps].clone()
                    torch.cuda.synchronize(x.device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        x_in = torch.cat([g_x, g_x], dim=0)
                        out_cat = self.estimator.forward_cached(x_in, g_t, static_cache)
                        dphi_dt, cfg_dphi_dt = out_cat.chunk(2, dim=0)
                        vel = cfg_pos * dphi_dt - cfg_neg * cfg_dphi_dt
                        g_x.add_(vel * g_dt)
                        g_x[:, :, :prompt_len].zero_()
                    # Capture does not execute ops; ensure g_x matches current x before replay
                    g_x.copy_(x)
                except Exception:
                    graph = None

            if graph is not None and g_x is not None and g_t is not None and g_dt is not None:
                for s in range(warmup_steps, total_steps):
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Diffusion cancelled by user.")
                    g_t.copy_(t_steps[s])
                    g_dt.copy_(dt_steps[s])
                    graph.replay()
                    _notify(s + 1)
                return g_x

            for s in range(warmup_steps, total_steps):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Diffusion cancelled by user.")
                x = _eager_step(x, t_steps[s], dt_steps[s])
                _notify(s + 1)
            return x

        # Fallback path (unbatched CFG, non-cached estimator, or explicit f0 tensor)
        t, dt = t_span[0], t_span[1] - t_span[0]
        if use_batched_cfg:
            prompt_cat = torch.cat([prompt_x, torch.zeros_like(prompt_x)], dim=0)
            x_lens_cat = torch.cat([x_lens, x_lens], dim=0)
            style_cat = torch.cat([style, torch.zeros_like(style)], dim=0)
            mu_cat = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        elif use_cfg:
            zeros_prompt = torch.zeros_like(prompt_x)
            zeros_style = torch.zeros_like(style)
            zeros_mu = torch.zeros_like(mu)

        for step in range(1, len(t_span)):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Diffusion cancelled by user.")

            if use_batched_cfg:
                x_in = torch.cat([x, x], dim=0)
                t_in = t.unsqueeze(0).expand(x_in.size(0))
                out_cat = self.estimator(x_in, prompt_cat, x_lens_cat, t_in, style_cat, mu_cat, None)
                dphi_dt, cfg_dphi_dt = out_cat.chunk(2, dim=0)
                dphi_dt = (1.0 + inference_cfg_rate) * dphi_dt - inference_cfg_rate * cfg_dphi_dt
            else:
                t_in = t.unsqueeze(0)
                dphi_dt = self.estimator(x, prompt_x, x_lens, t_in, style, mu, f0)
                if use_cfg:
                    cfg_dphi_dt = self.estimator(
                        x, zeros_prompt, x_lens, t_in, zeros_style, zeros_mu, None
                    )
                    dphi_dt = (1.0 + inference_cfg_rate) * dphi_dt - inference_cfg_rate * cfg_dphi_dt

            x = x + dt * dphi_dt
            t = t + dt
            if step < total_steps:
                dt = t_span[step + 1] - t
            x[:, :, :prompt_len] = 0
            _notify(step)

        return x

    def forward(self, x1, x_lens, prompt_lens, mu, style, f0=None):
        """Computes diffusion loss

        Args:
            x1 (torch.Tensor): Target
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): target mask
                shape: (batch_size, 1, mel_timesteps)
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            spks (torch.Tensor, optional): speaker embedding. Defaults to None.
                shape: (batch_size, spk_emb_dim)

        Returns:
            loss: conditional flow matching loss
            y: conditional flow
                shape: (batch_size, n_feats, mel_timesteps)
        """
        b, _, t = x1.shape

        # random timestep
        t = torch.rand([b, 1, 1], device=mu.device, dtype=x1.dtype)
        # sample noise p(x_0)
        z = torch.randn_like(x1)

        y = (1 - (1 - self.sigma_min) * t) * z + t * x1
        u = x1 - (1 - self.sigma_min) * z

        prompt = torch.zeros_like(x1)
        for bib in range(b):
            prompt[bib, :, :prompt_lens[bib]] = x1[bib, :, :prompt_lens[bib]]
            # range covered by prompt are set to 0
            y[bib, :, :prompt_lens[bib]] = 0
            if self.zero_prompt_speech_token:
                mu[bib, :, :prompt_lens[bib]] = 0

        estimator_out = self.estimator(y, prompt, x_lens, t.squeeze(), style, mu, f0)
        loss = 0
        for bib in range(b):
            loss += self.criterion(estimator_out[bib, :, prompt_lens[bib]:x_lens[bib]], u[bib, :, prompt_lens[bib]:x_lens[bib]])
        loss /= b

        return loss, y



class CFM(BASECFM):
    def __init__(self, args):
        super().__init__(
            args
        )
        if args.dit_type == "DiT":
            self.estimator = DiT(args)
        else:
            raise NotImplementedError(f"Unknown diffusion type {args.dit_type}")
