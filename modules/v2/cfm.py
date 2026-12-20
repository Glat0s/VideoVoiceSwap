import torch


class CFM(torch.nn.Module):
    def __init__(
        self,
        estimator: torch.nn.Module,
    ):
        super().__init__()
        self.sigma_min = 1e-6
        self.estimator = estimator
        self.in_channels = estimator.in_channels
        self.criterion = torch.nn.L1Loss()

    @torch.inference_mode()
    def inference(
        self,
        mu: torch.Tensor,
        x_lens: torch.Tensor,
        prompt: torch.Tensor,
        style: torch.Tensor,
        n_timesteps: int = 30,
        temperature: float = 1.0,
        inference_cfg_rate=None,
        random_voice: bool = False,
        step_callback=None,
        cancel_event=None,
        use_cuda_graph: bool = True,
    ):
        """Forward diffusion with Sway sampling, MegaTTS3 multi-CFG, and CUDA Graph replay."""
        if inference_cfg_rate is None:
            inference_cfg_rate = [0.7, 0.7]
        B, T = mu.size(0), mu.size(1)
        z = torch.randn([B, self.in_channels, T], device=mu.device) * temperature
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device)
        t_span = t_span + (-1) * (torch.cos(torch.pi / 2 * t_span) - 1 + t_span)
        return self.solve_euler(
            z,
            x_lens,
            prompt,
            mu,
            style,
            t_span,
            inference_cfg_rate=inference_cfg_rate,
            random_voice=random_voice,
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
        inference_cfg_rate=None,
        random_voice: bool = False,
        step_callback=None,
        cancel_event=None,
        use_cuda_graph: bool = True,
    ):
        if inference_cfg_rate is None:
            inference_cfg_rate = [0.7, 0.7]
        total_steps = len(t_span) - 1
        if total_steps <= 0:
            return x

        prompt_len = prompt.size(-1)
        prompt_x = torch.zeros_like(x)
        prompt_x[..., :prompt_len] = prompt[..., :prompt_len]
        x[..., :prompt_len] = 0

        r0, r1 = float(inference_cfg_rate[0]), float(inference_cfg_rate[1])
        zeros_p = torch.zeros_like(prompt_x)
        zeros_s = torch.zeros_like(style)
        zeros_m = torch.zeros_like(mu)

        if random_voice:
            mode = "random"
            n_rep = 2
            p_cat = torch.cat([zeros_p, zeros_p], dim=0)
            l_cat = torch.cat([x_lens, x_lens], dim=0)
            s_cat = torch.cat([zeros_s, zeros_s], dim=0)
            m_cat = torch.cat([mu, zeros_m], dim=0)
        elif r0 == 0.0 and r1 == 0.0:
            mode = "nocfg"
            n_rep = 1
            p_cat, l_cat, s_cat, m_cat = prompt_x, x_lens, style, mu
        elif r0 == 0.0:
            mode = "sim"
            n_rep = 2
            p_cat = torch.cat([prompt_x, zeros_p], dim=0)
            l_cat = torch.cat([x_lens, x_lens], dim=0)
            s_cat = torch.cat([style, zeros_s], dim=0)
            m_cat = torch.cat([mu, mu], dim=0)
        elif r1 == 0.0:
            mode = "int"
            n_rep = 2
            p_cat = torch.cat([prompt_x, zeros_p], dim=0)
            l_cat = torch.cat([x_lens, x_lens], dim=0)
            s_cat = torch.cat([style, zeros_s], dim=0)
            m_cat = torch.cat([mu, zeros_m], dim=0)
        else:
            mode = "dual"
            n_rep = 3
            p_cat = torch.cat([prompt_x, zeros_p, zeros_p], dim=0)
            l_cat = torch.cat([x_lens, x_lens, x_lens], dim=0)
            s_cat = torch.cat([style, zeros_s, zeros_s], dim=0)
            m_cat = torch.cat([mu, mu, zeros_m], dim=0)

        static_cache = self.estimator.prepare_static_cache(p_cat, l_cat, s_cat, m_cat)
        B = x.size(0)
        t_steps = t_span[:-1].unsqueeze(1).expand(total_steps, n_rep * B).contiguous()
        dt_steps = (t_span[1:] - t_span[:-1]).contiguous()
        cb_stride = max(1, total_steps // 12)

        def _notify(step_num: int) -> None:
            if step_callback is not None and (
                step_num == total_steps or step_num == 1 or (step_num % cb_stride == 0)
            ):
                step_callback(step_num, total_steps)

        def _combine(out_cat):
            if mode == "nocfg":
                return out_cat
            if mode == "random":
                return (1.0 + r0) * out_cat[0:B] - r0 * out_cat[B : 2 * B]
            if mode == "sim":
                return (1.0 + r1) * out_cat[0:B] - r1 * out_cat[B : 2 * B]
            if mode == "int":
                return (1.0 + r0) * out_cat[0:B] - r0 * out_cat[B : 2 * B]
            return (
                (1.0 + r0 + r1) * out_cat[0:B]
                - r1 * out_cat[B : 2 * B]
                - r0 * out_cat[2 * B : 3 * B]
            )

        def _eager_step(cur_x, t_in, dt_val):
            x_in = cur_x if n_rep == 1 else cur_x.repeat(n_rep, 1, 1)
            vel = _combine(self.estimator.forward_cached(x_in, t_in, static_cache))
            cur_x = cur_x + dt_val * vel
            cur_x[:, :, :prompt_len] = 0
            return cur_x

        warmup_steps = min(2, total_steps)
        for s in range(warmup_steps):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Seed-VC v2 diffusion cancelled by user.")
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
                    x_in = g_x if n_rep == 1 else g_x.repeat(n_rep, 1, 1)
                    vel = _combine(self.estimator.forward_cached(x_in, g_t, static_cache))
                    g_x.add_(vel * g_dt)
                    g_x[:, :, :prompt_len].zero_()
                g_x.copy_(x)
            except Exception:
                graph = None

        if graph is not None and g_x is not None and g_t is not None and g_dt is not None:
            for s in range(warmup_steps, total_steps):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Seed-VC v2 diffusion cancelled by user.")
                g_t.copy_(t_steps[s])
                g_dt.copy_(dt_steps[s])
                graph.replay()
                _notify(s + 1)
            return g_x

        for s in range(warmup_steps, total_steps):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Seed-VC v2 diffusion cancelled by user.")
            x = _eager_step(x, t_steps[s], dt_steps[s])
            _notify(s + 1)
        return x

    def forward(self, x1, x_lens, prompt_lens, mu, style):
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

        estimator_out = self.estimator(y, prompt, x_lens, t.squeeze(), style, mu)
        loss = 0
        for bib in range(b):
            loss += self.criterion(estimator_out[bib, :, prompt_lens[bib]:x_lens[bib]], u[bib, :, prompt_lens[bib]:x_lens[bib]])
        loss /= b

        return loss
