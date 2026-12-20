"""YingMusic-SVC Conditional Flow Matching with style_r, Batched CFG, and CUDA Graph replay."""

from __future__ import annotations

import torch

from modules.yingmusic.diffusion_transformer import DiT


class YingMusicCFM(torch.nn.Module):
    def __init__(self, args) -> None:
        super().__init__()
        self.sigma_min = 1e-6
        self.in_channels = args.DiT.in_channels
        self.zero_prompt_speech_token = getattr(args.DiT, "zero_prompt_speech_token", False)
        self.estimator = DiT(args)

    @torch.inference_mode()
    def inference(
        self,
        mu,
        x_lens,
        prompt,
        style,
        n_timesteps: int,
        temperature: float = 1.0,
        inference_cfg_rate: float = 0.7,
        style_r=None,
        batched_cfg: bool = True,
        step_callback=None,
        cancel_event=None,
        use_cuda_graph: bool = True,
    ):
        B, T = mu.size(0), mu.size(1)
        z = torch.randn([B, self.in_channels, T], device=mu.device) * temperature
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device)
        return self.solve_euler(
            z,
            x_lens,
            prompt,
            mu,
            style,
            t_span,
            inference_cfg_rate=inference_cfg_rate,
            style_r=style_r,
            batched_cfg=batched_cfg,
            step_callback=step_callback,
            cancel_event=cancel_event,
            use_cuda_graph=use_cuda_graph,
        )

    def solve_euler(
        self,
        x,
        x_lens,
        prompt,
        mu,
        style,
        t_span,
        inference_cfg_rate: float = 0.7,
        style_r=None,
        batched_cfg: bool = True,
        step_callback=None,
        cancel_event=None,
        use_cuda_graph: bool = True,
    ):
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
        cb_stride = max(1, total_steps // 12)

        def _notify(step_num: int) -> None:
            if step_callback is not None and (
                step_num == total_steps or step_num == 1 or (step_num % cb_stride == 0)
            ):
                step_callback(step_num, total_steps)

        B = x.size(0)
        if use_cfg and batched_cfg:
            prompt_cat = torch.cat([prompt_x, torch.zeros_like(prompt_x)], dim=0)
            x_lens_cat = torch.cat([x_lens, x_lens], dim=0)
            style_cat = torch.cat([style, torch.zeros_like(style)], dim=0)
            mu_cat = torch.cat([mu, torch.zeros_like(mu)], dim=0)
            style_r_cat = (
                torch.cat([style_r, torch.zeros_like(style_r)], dim=0)
                if style_r is not None
                else None
            )
            static_cache = self.estimator.prepare_static_cache(
                prompt_cat, x_lens_cat, style_cat, mu_cat, style_r=style_r_cat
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

            warmup_steps = min(2, total_steps)
            for s in range(warmup_steps):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Diffusion cancelled by user.")
                x = _eager_step(x, t_steps[s], dt_steps[s])
                _notify(s + 1)

            if warmup_steps >= total_steps:
                return x

            graph = None
            g_x = g_t = g_dt = None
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

        # Non-batched or CFG=0 fallback
        static_cache = self.estimator.prepare_static_cache(
            prompt_x, x_lens, style, mu, style_r=style_r
        )
        null_cache = (
            self.estimator.prepare_static_cache(
                torch.zeros_like(prompt_x),
                x_lens,
                torch.zeros_like(style),
                torch.zeros_like(mu),
                style_r=torch.zeros_like(style_r) if style_r is not None else None,
            )
            if use_cfg
            else None
        )
        for s in range(total_steps):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Diffusion cancelled by user.")
            t_in = t_span[s : s + 1].expand(B)
            dt = t_span[s + 1] - t_span[s]
            dphi_dt = self.estimator.forward_cached(x, t_in, static_cache)
            if use_cfg and null_cache is not None:
                cfg_dphi_dt = self.estimator.forward_cached(x, t_in, null_cache)
                dphi_dt = (1.0 + inference_cfg_rate) * dphi_dt - inference_cfg_rate * cfg_dphi_dt
            x = x + dt * dphi_dt
            x[:, :, :prompt_len] = 0
            _notify(s + 1)
        return x
