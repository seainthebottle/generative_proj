# 부록 C. 핵심 코드 (각주 포함)

저장소 소스에서 그대로 옮겼다(`python scripts/build_code_appendix.py`로 다시 만든다). 각 묶음 앞의 【주】는 보고서 본문과의 연결이고, 코드 안의 주석·docstring은 구현 의도다.

## C.1 Element-wise conditional affine 변환(EL)

【주 1】 ProFITi 논문 식 14. Query마다 조건 embedding h로부터 scale과 shift를 만들어 값 y를 변환한다. Log scale을 tanh로 ±3 안에 묶어 inverse가 수치적으로 안정되게 했다.

파일: `ventflow/models/profiti.py`

```python
class ConditionalAffine(nn.Module):
    def __init__(self, d_model: int, max_log_scale: float = 3.0):
        super().__init__()
        self.max_log_scale = max_log_scale
        self.net = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _params(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.net(h)
        m = self.max_log_scale
        return m * torch.tanh(raw[..., 0] / m), raw[..., 1]

    def forward(self, y, h, mask):
        s, t = self._params(h)
        s = _masked(s, mask)
        t = _masked(t, mask)
        return y * torch.exp(s) + t, s.sum(-1)

    def inverse(self, z, h, mask):
        s, t = self._params(h)
        s = _masked(s, mask)
        t = _masked(t, mask)
        return (z - t) * torch.exp(-s)
```

## C.2 SITA와 row diagonal dominance

【주 2】 ProFITi 논문 식 8–10. Lower-triangular 행렬이므로 determinant는 대각 원소의 곱이고, inverse는 전진 대입으로 구한다. 이 연구는 각 행의 off-diagonal 절댓값 합을 대각 원소의 ρ = 0.9배 미만으로 묶어(row diagonal dominance), 학습 때보다 긴 grid query 목록을 생성할 때도 inverse가 발산하지 않게 했다(보고서 부록 A.3 표).

파일: `ventflow/models/profiti.py`

```python
class SITA(nn.Module):
    def __init__(self, d_model: int, d_attn: int, eps: float = 1e-3, norm: str = "row", rho: float = 0.9):
        super().__init__()
        if norm not in ("row", "sqrt"):
            raise ValueError(norm)
        if not 0.0 < rho < 1.0:
            raise ValueError(f"sita_rho는 (0, 1) 안이어야 합니다: {rho}")
        self.q = nn.Linear(d_model, d_attn)
        self.k = nn.Linear(d_model, d_attn)
        self.diag = nn.Linear(d_model, 1)
        self.eps = eps
        self.norm = norm
        self.rho = rho
        self.scale = 1.0 / math.sqrt(d_attn)
        # 초기에는 항등에 가깝게: softplus(log(e-1)) = 1
        nn.init.zeros_(self.diag.weight)
        nn.init.constant_(self.diag.bias, math.log(math.e - 1))

    def matrix(self, h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Q = h.shape[1]
        scores = torch.tanh(self.q(h) @ self.k(h).transpose(1, 2) * self.scale)
        idx = torch.arange(Q, device=h.device)
        strict_lower = idx[:, None] > idx[None, :]
        pair = mask[:, :, None] & mask[:, None, :] & strict_lower
        diag = F.softplus(self.diag(h).squeeze(-1)) + self.eps
        diag = torch.where(mask, diag, torch.ones_like(diag))
        w = torch.where(pair, scores, torch.zeros_like(scores))
        if self.norm == "row":
            # Σ_j |A_ij| = ρ·d_i·S/(1+S) < ρ·d_i (S = Σ_j |w_ij|). D⁻¹A = I + N, ‖N‖_∞ < ρ이므로
            # ‖(D⁻¹A)⁻¹‖_∞ ≤ 1/(1−ρ): 역변환(삼각 풀이)의 증폭이 질의 수와 무관하게 묶인다.
            off = self.rho * diag[..., None] * w / (1.0 + w.abs().sum(-1, keepdim=True))
        else:
            off = w * torch.rsqrt(idx.clamp(min=1).to(h.dtype))[None, :, None]
        return off + torch.diag_embed(diag), diag

    def forward(self, y, h, mask):
        A, diag = self.matrix(h, mask)
        z = (A @ y.unsqueeze(-1)).squeeze(-1)
        return z, _masked(torch.log(diag), mask).sum(-1)

    def inverse(self, z, h, mask):
        A, _ = self.matrix(h, mask)
        return torch.linalg.solve_triangular(A, z.unsqueeze(-1), upper=False).squeeze(-1)
```

## C.3 Shiesh activation

【주 3】 ProFITi 논문 식 12–13. ODE ∂v/∂τ = tanh(b·v)의 해로 만든, invertible하고 실수 전체를 덮는 activation이다. Inverse와 log 미분이 닫힌 형태여서 exact log-likelihood 계산에 그대로 들어간다.

파일: `ventflow/models/profiti.py`

```python
def _shiesh_core(x: torch.Tensor, c: float) -> torch.Tensor:
    """asinh(e^c · sinh(x)). |x|가 크면 sign(x)·(|x| + c)로 근사해 overflow를 막는다(오차 ~e^-40)."""
    xc = x.clamp(-_SHIESH_THRESHOLD, _SHIESH_THRESHOLD)
    exact = torch.asinh(math.exp(c) * torch.sinh(xc))
    approx = torch.sign(x) * (x.abs() + c)
    return torch.where(x.abs() <= _SHIESH_THRESHOLD, exact, approx)
```

```python
def _shiesh_log_derivative(x: torch.Tensor, c: float) -> torch.Tensor:
    """d/dx asinh(e^c sinh x)의 로그. |x|가 크면 0으로 수렴한다."""
    xc = x.clamp(-_SHIESH_THRESHOLD, _SHIESH_THRESHOLD)
    exact = c + torch.log(torch.cosh(xc)) - 0.5 * torch.log1p(math.exp(2 * c) * torch.sinh(xc) ** 2)
    return torch.where(x.abs() <= _SHIESH_THRESHOLD, exact, torch.zeros_like(x))
```

```python
class Shiesh(nn.Module):
    def __init__(self, b: float = 1.0):
        super().__init__()
        self.b = b

    def forward(self, u, h, mask):
        b = self.b
        v = _shiesh_core(b * u, b) / b
        logdet = _masked(_shiesh_log_derivative(b * u, b), mask).sum(-1)
        return torch.where(mask, v, u), logdet

    def inverse(self, v, h, mask):
        b = self.b
        u = _shiesh_core(b * v, -b) / b
        return torch.where(mask, u, v)
```

## C.4 Conditional triangular flow(profiti-block을 쌓은 f⁻¹)

【주 4】 ProFITi 논문 식 15. EL → SITA → Shiesh block을 쌓고 끝에 EL을 하나 더 둔다. forward는 데이터 y를 base noise z로 보내며 z와 log-determinant를 돌려주고, inverse는 z에서 y를 만드는 생성 방향이다.

파일: `ventflow/models/profiti.py`

```python
class ConditionalTriangularFlow(nn.Module):
    def __init__(self, cfg: ProFITiConfig):
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(cfg.n_flow_blocks):
            layers += [
                ConditionalAffine(cfg.d_model),
                SITA(cfg.d_model, cfg.d_attn, norm=cfg.sita_norm, rho=cfg.sita_rho),
                Shiesh(),
            ]
        layers.append(ConditionalAffine(cfg.d_model))
        self.layers = nn.ModuleList(layers)

    def forward(self, y, h, mask):
        """데이터 → 잠재. (z, log|det ∂z/∂y|)를 돌려준다."""
        logdet = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
        y = _masked(y, mask)
        for layer in self.layers:
            y, ld = layer(y, h, mask)
            logdet = logdet + ld
        return y, logdet

    def inverse(self, z, h, mask):
        """잠재 → 데이터."""
        z = _masked(z, mask)
        for layer in reversed(self.layers):
            z = layer.inverse(z, h, mask)
        return z
```

## C.5 Log-likelihood의 분해와 NF의 exact density

【주 5】 보고서 2장과 부록 A.2의 분해 log p(Y|H,a) = log p(S|H,a) + log p(T|S,H,a) + log p(Y_cont|S,T,H,a)를 구현한다. 세 성분(state 경로, treatment 경로, 연속 임상 변수)의 log-likelihood를 따로 계산하므로 epoch도 성분별로 고른다. 연속 임상 변수 생성기가 FM이면 그 성분의 log-likelihood 자리에 CFM loss의 −½배를 넣는다. _flow_log_density는 ProFITi 논문 식 3의 change-of-variables 공식이다.

파일: `ventflow/models/profiti.py`

```python
def log_prob_parts(self, batch: ForecastBatch) -> dict[str, torch.Tensor]:
    """사례별 로그우도 성분: flow(연속 질의, 이산 사슬이 없으면 전부)와 path(상태 사슬), 각 개수.
    FM이면 flow 자리는 CFM 손실의 −½배다(models/fm.py). 학습 중 cfg_drop이면 흐름 쪽 조건(전략·상태 경로·
    처치 경로)을 그 확률로 뺀다(NF·FM 공통). 상태·처치 사슬은 전용 인코더로 늘 전략을 본다."""
    fm = self.is_fm
    fb, drop = batch, None
    if self.training and getattr(self.cfg, "cfg_drop", 0.0) > 0:
        # 무조건 쪽은 전략 정보를 모두 뺀다: 전략 임베딩 + 흐름에 들어가는 상태·처치 경로(사슬 학습은 그대로)
        drop = torch.rand(batch.batch_size, device=batch.strategy.device) < self.cfg.cfg_drop
        fb = replace(batch, strategy=torch.where(drop, torch.full_like(batch.strategy, -1), batch.strategy))
    unk = lambda x: x if drop is None else torch.where(drop.unsqueeze(-1), torch.full_like(x, -1), x)  # noqa: E731
    c = self.condition(fb)
    y = torch.gather(batch.query_value, 1, c["perm"])
    fmask = self.flow_mask(c["var"], c["mask"])
    h = c["h"]
    out = {}
    if self.cfg.discrete_states:
        path = batch.state_path
        if path.shape != (batch.batch_size, N_HOURS):
            raise ValueError("이산 상태 사슬 모델에는 batch.state_path [B, 24]가 필요합니다.")
        mem, valid = self._state_memory(batch, c)
        s = None
        if self.cfg.abrupt_cond:
            s = batch.abrupt
            if s.shape != (batch.batch_size,):
                raise ValueError("급변 조건 모델에는 batch.abrupt [B]가 필요합니다.")
            mu, sd = self.states.abrupt_dist(mem, batch.abrupt_pre)
            known = torch.isfinite(s)
            ll = -0.5 * ((torch.nan_to_num(s) - mu) / sd) ** 2 - torch.log(sd) - 0.5 * _LOG_2PI
            out["abrupt"], out["abrupt_n"] = torch.where(known, ll, torch.zeros_like(ll)), known.long()
        out["path"], out["path_n"] = self._path_log_prob(mem, valid, path, s)
        if self.treats is not None:
            tp = batch.treat_path
            if tp.shape != (batch.batch_size, N_HOURS):
                raise ValueError("처치 사슬 모델에는 batch.treat_path [B, 24]가 필요합니다.")
            out["treat"], out["treat_n"] = self.treats.log_prob(mem, valid, tp, batch.treat0, path)
            h = self._with_treat(h, c["time"], unk(tp))
        h = self.path_cond(h, c["time"], unk(path), s)
    if fm:
        gen = None if self.training else torch.Generator().manual_seed(0)  # 검증 손실은 같은 τ·z로
        out["flow"] = cfm_loss(self.flow, y, h, fmask, gen)
    else:
        out["flow"] = self._flow_log_density(y, h, fmask)
    out["flow_n"] = fmask.sum(-1)
    return out
```

```python
def _flow_log_density(self, y, h, fmask) -> torch.Tensor:
    """NF 연속 질의의 정확한 로그 밀도(논문 식 3) [N]."""
    z, logdet = self.flow(y, h, fmask)
    return _masked(-0.5 * (z**2 + _LOG_2PI), fmask).sum(-1) + logdet
```

## C.6 Generative order: state → treatment → 연속 임상 변수

【주 6】 보고서 3장과 부록 B.2에서 treatment 지정 생성이 실패한 원인이 이 순서에 있다. 모델은 24시간 respiratory support state 경로를 먼저 뽑고, 그 경로를 조건으로 treatment 경로를 뽑은 뒤, 마지막으로 같은 시각의 treatment를 조건으로 연속 임상 변수를 생성한다. 그래서 treatment를 지정해도 state 경로는 바뀌지 않고, 연속 임상 변수는 그 treatment를 받은 환자 집단으로 conditioning될 뿐이다(intervention이 아니다).

파일: `ventflow/models/profiti.py`

```python
def _sample_with_states(self, batch, c, z, h, mask, n, generator, first_allowed=None, h_null=None) -> torch.Tensor:
    """경로를 뽑고, 그 경로를 조건으로 연속 질의를 흐름에서 뽑은 뒤 상태 질의 자리를 채운다. [n·B, Q]"""
    s = self.draw_abrupt(batch, n, generator, cond=c) if self.cfg.abrupt_cond else None
    path = self.sample_paths(batch, n, generator, cond=c, s=s, first_allowed=first_allowed)
    time, var = self._expand(c["time"], n), self._expand(c["var"], n)
    fmask = self.flow_mask(var, mask)
    B = batch.batch_size
    self.last_path = path.reshape(n, B, N_HOURS)
    if self.treats is not None:
        tpath = self.sample_treats(batch, path, n, generator, cond=c)
        self.last_treat = tpath.reshape(n, B, N_HOURS)
        h = self._with_treat(h, time, tpath)
        if h_null is not None:
            h_null = self._with_treat(h_null, time, torch.full_like(tpath, -1))
    if h_null is not None:  # 무조건 쪽: 전략·상태·처치 경로 모두 모름(학습의 cfg_drop과 같게)
        h_null = self.path_cond(h_null, time, torch.full_like(path, -1), s)
    hc = self.path_cond(h, time, path, s)
    y = self._decode(z, hc, fmask, h_null)
    if h_null is not None and not self.is_fm:
        # NF: 정확한 밀도 비. CFGSampler가 [·]^(w−1)로 재표집해 p(Y|H,c)^w p(Y|H)^(1−w)에서 뽑는다
        self.last_log_ratio = (self._flow_log_density(y, hc, fmask)
                               - self._flow_log_density(y, h_null, fmask)).reshape(n, B)
    idx = hour_index(time)
    dead = (path.gather(1, idx) == DEAD).to(y.dtype)
    ss = carry_alive(path).gather(1, idx).to(y.dtype)
    y = torch.where(var == self.cfg.ss_var, (ss - self.cfg.ss_center) / self.cfg.ss_scale, y)
    return torch.where(var == self.cfg.death_var, dead, y)
```

## C.7 State model의 생성과 첫 state 제약

【주 7】 보고서 2장의 state-constrained conditioning. first_allowed로 첫 시각 state 분포를 결정 a와 양립하는 state 집합 S_a로 잘라 다시 정규화한 뒤, 이후 시각은 autoregressive하게 이어 뽑는다. 그 결과 p(Y | H, S₁ ∈ S_a)에서 버리는 표본 없이 정확히 뽑는다.

파일: `ventflow/models/states.py`

```python
@torch.no_grad()
def sample(self, memory, memory_valid, u: torch.Tensor, s: torch.Tensor | None = None,
           first_allowed: torch.Tensor | None = None) -> torch.Tensor:
    """u [B, n, 24] 균일 난수, s [B, n] 급변 점수 → 경로 [B, n, 24].

    first_allowed [B, 6] bool: 주면 첫 시각(+1h) 상태를 이 집합으로 제한해 다시 정규화한다. 사슬이 자기회귀라
    이후 시각은 그대로 이어 뽑으므로 p(S | H, S_1 ∈ 집합)에서 정확히 뽑는다(버리는 표본 없음)."""
    B, n, _ = u.shape
    prev = torch.full((B, n, N_HOURS), UNKNOWN, dtype=torch.long, device=u.device)
    prev[..., 0] = START
    path = torch.empty((B, n, N_HOURS), dtype=torch.long, device=u.device)
    for h in range(N_HOURS):
        p = torch.softmax(self.logits(memory, memory_valid, prev[..., : h + 1], s)[..., h, :], dim=-1)
        if h == 0 and first_allowed is not None:
            p = p * first_allowed.unsqueeze(1).to(p.dtype)
            p = p / p.sum(-1, keepdim=True).clamp(min=1e-12)
        st = (torch.cumsum(p, -1) < u[..., h : h + 1]).sum(-1).clamp(max=N_STATES - 1)
        path[..., h] = st
        if h + 1 < N_HOURS:
            prev[..., h + 1] = st
    return path
```

## C.8 Treatment model의 생성과 treatment 지정

【주 8】 시간별 treatment를 4개 범주(sedative 지속 주입 여부 + 2 × vasopressor 사용 여부로 부호화)로 뽑는다. fixed를 주면 그 시각의 treatment를 지정한 값으로 고정한다(보고서 부록 B.2의 treatment 지정 생성).

파일: `ventflow/models/states.py`

```python
@torch.no_grad()
def sample(self, memory, memory_valid, u: torch.Tensor, t0: torch.Tensor, spath: torch.Tensor,
           fixed: torch.Tensor | None = None) -> torch.Tensor:
    """u [B, n, 24] 균일 난수, t0 [B], spath [B, n, 24] → 처치 경로 [B, n, 24](사망 뒤 −1).

    fixed [B, 24](−1 = 자유): 주면 그 시각의 처치를 그 값으로 둔다(처치를 지정한 생성, 해석은 보고서 한계 참고)."""
    B, n, _ = u.shape
    first = torch.where(t0 < 0, torch.full_like(t0, TX_UNKNOWN), t0)
    prev = torch.full((B, n, N_HOURS), TX_UNKNOWN, dtype=torch.long, device=u.device)
    prev[..., 0] = first.unsqueeze(1)
    cur = self._state_in(spath)
    out = torch.empty((B, n, N_HOURS), dtype=torch.long, device=u.device)
    for h in range(N_HOURS):
        p = torch.softmax(self.logits(memory, memory_valid, prev[..., : h + 1], cur[..., : h + 1])[..., h, :], dim=-1)
        st = (torch.cumsum(p, -1) < u[..., h : h + 1]).sum(-1).clamp(max=N_TX - 1)
        if fixed is not None:
            fh = fixed[:, h].unsqueeze(1).expand_as(st)
            st = torch.where(fh >= 0, fh, st)
        out[..., h] = st
        if h + 1 < N_HOURS:
            prev[..., h + 1] = st
    return torch.where(spath == DEAD, torch.full_like(out, -1), out)
```

## C.9 Conditional Flow Matching과 classifier-free guidance

【주 9】 보고서 2장과 부록 B.4의 FM. Noise z와 데이터 y를 잇는 직선 경로 y_τ = (1−τ)z + τy 위에서 목표 속도 y − z를 regression으로 배우고, 생성할 때는 midpoint method로 적분한다. 조건을 모두 가린 embedding h_null을 주면 classifier-free guidance로 v_∅ + w(v_c − v_∅)를 쓴다(v_c: 조건부 velocity, v_∅: 조건 없는 velocity).

파일: `ventflow/models/fm.py`

```python
class VelocityField(nn.Module):
    """v_θ(y_τ, τ; h): 질의 집합 [N, Q] → 속도 [N, Q]."""

    def __init__(self, cfg: ProFITiConfig):
        super().__init__()
        d = cfg.d_model
        self.y_in = nn.Linear(1, d)
        self.tau = TauEncoding(d)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.dim_ff, cfg.dropout, batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, num_layers=int(getattr(cfg, "fm_layers", 3)), enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, y: torch.Tensor, tau: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """y [N, Q], tau [N], h [N, Q, d], mask [N, Q](True = 연속 질의) → v [N, Q](mask 밖은 0)."""
        x = h + self.y_in(y.unsqueeze(-1)) + self.tau(tau).unsqueeze(1)
        x = self.layers(x, src_key_padding_mask=_safe_padding_mask(mask))
        v = self.out(x).squeeze(-1)
        return torch.where(mask, v, torch.zeros_like(v))
```

```python
def cfm_loss(field: VelocityField, y: torch.Tensor, h: torch.Tensor, mask: torch.Tensor,
             generator: torch.Generator | None = None) -> torch.Tensor:
    """사례별 CFM 손실의 −½배(로그우도 자리에 쓰는 값) [N]."""
    N = y.shape[0]
    tau = torch.rand(N, generator=generator).to(y.device, y.dtype)
    z = torch.randn(y.shape, generator=generator).to(y.device, y.dtype)
    y0 = torch.where(mask, y, torch.zeros_like(y))
    yt = (1 - tau[:, None]) * z + tau[:, None] * y0
    v = field(torch.where(mask, yt, torch.zeros_like(yt)), tau, h, mask)
    err = torch.where(mask, (v - (y0 - z)) ** 2, torch.zeros_like(v))
    return -0.5 * err.sum(-1)
```

```python
@torch.no_grad()
def integrate(field: VelocityField, z: torch.Tensor, h: torch.Tensor, mask: torch.Tensor, steps: int = 16,
              h_null: torch.Tensor | None = None, w: float = 1.0) -> torch.Tensor:
    """dy/dτ = v(y, τ)를 τ = 0 → 1로 중점법 적분. h_null을 주면 classifier-free guidance(세기 w)."""
    def vel(y, tau):
        t = torch.full((y.shape[0],), tau, device=y.device, dtype=y.dtype)
        v = field(y, t, h, mask)
        if h_null is not None and w != 1.0:
            v0 = field(y, t, h_null, mask)
            v = v0 + w * (v - v0)
        return v

    y = torch.where(mask, z, torch.zeros_like(z))
    dt = 1.0 / steps
    for k in range(steps):
        tau = k * dt
        mid = y + 0.5 * dt * vel(y, tau)
        y = y + dt * vel(mid, tau + 0.5 * dt)
    return torch.where(mask, y, torch.zeros_like(y))
```

## C.10 Classifier guidance

【주 10】 보고서 2장의 classifier guidance. 결정 없이 학습한 모델에서 뽑은 proposal 표본 중 첫 시각 state가 결정 a와 모순되는 표본을 버리고(filter), 남은 표본을 classifier 확률로 importance resampling한다. 보고서 부록 B.3에서 classifier guidance가 보인 개선은 대부분 이 filter에서 왔다.

파일: `ventflow/guidance/sampler.py`

```python
@torch.no_grad()
def sample(self, examples: list[CaseExample], strategies, seed: int) -> tuple[list[np.ndarray], list[dict]]:
    """사례별 [n_out, Q_원래] 정규화 표본(실패하면 NaN)과 진단. strategies: 사례별 0(발관)/1(유지)."""
    cfg = self.cfg
    gen = torch.Generator().manual_seed(seed)
    outs, diags = [], []
    for s in range(0, len(examples), cfg.batch_size):
        chunk = examples[s : s + cfg.batch_size]
        prep = [ensure_queries(ex, self.pairs) for ex in chunk]
        batch = collate_examples([p[0] for p in prep], max_queries=None, max_history=cfg.max_history,
                                 pad_multiple=64).to(self.device)
        B = len(chunk)
        ctx = self.clf.context(*self.base.encoder.encode_history(batch))  # [B, d]
        props = torch.cat([self.base.sample(batch, min(cfg.chunk, cfg.n_proposals - k), generator=gen)
                           for k in range(0, cfg.n_proposals, cfg.chunk)])  # [M, B, Q]
        M = props.shape[0]
        idx = torch.as_tensor(np.stack([p[1] for p in prep]), device=props.device)  # [B, T·V + 1]
        picked = props.gather(-1, idx.unsqueeze(0).expand(M, -1, -1))  # [M, B, T·V + 1]
        grid = picked[..., : self.T * self.V].reshape(M * B, self.T, self.V)
        logit = self.clf(ctx.unsqueeze(0).expand(M, -1, -1).reshape(M * B, -1), grid).reshape(M, B)
        a = torch.as_tensor(np.asarray(strategies[s : s + B]), device=logit.device)
        logp = StrategyClassifier.log_prob(logit, a.unsqueeze(0).expand(M, -1)).cpu().numpy()  # [M, B]
        ss1 = self.fs.to_raw("support_state", picked[..., -1].cpu().numpy())  # [M, B]
        props_np = props.cpu().numpy()
        for b, ex in enumerate(chunk):
            ab = int(a[b])
            ok = ss1[:, b] < 4 if ab == 0 else ss1[:, b] == 4
            p_a = np.exp(logp[:, b])
            p_ext = float(np.mean(p_a if ab == 0 else 1.0 - p_a))
            w = np.where(ok, np.exp(cfg.w * logp[:, b]), 0.0)
            ess = effective_sample_size(w)
            q = len(ex.query_time)
            if w.sum() > 0:
                out = props_np[resample(w, cfg.n_out, gen), b, :q]
            else:
                out = np.full((cfg.n_out, q), np.nan, dtype=np.float32)
            outs.append(out)
            diags.append({
                "strategy": ab,
                "p_extubation_given_H": p_ext,
                "discard_frac": float(1.0 - ok.mean()),
                "ess": ess,
                "ess_frac": ess / M,
                "low_ess": ess < cfg.ess_min_frac * M,
                "positivity_flag": not (cfg.positivity[0] <= p_ext <= cfg.positivity[1]),
                "failed": bool(w.sum() <= 0),
            })
    return outs, diags
```

## C.11 State-constrained conditioning

【주 11】 Classifier 없이 첫 state 제약(C.7)만으로 정확히 conditioning한다. 이론적으로 올바른 classifier는 indicator 1[S₁ ∈ S_a]이므로, classifier guidance(C.10)와 같은 분포를 겨냥한다.

파일: `ventflow/guidance/sampler.py`

```python
@torch.no_grad()
def sample(self, examples: list[CaseExample], strategies, seed: int) -> tuple[list[np.ndarray], list[dict]]:
    gen = torch.Generator().manual_seed(seed)
    outs, diags = [], []
    for s in range(0, len(examples), self.batch_size):
        chunk = examples[s : s + self.batch_size]
        batch = collate_examples(chunk, max_queries=None, max_history=self.max_history, pad_multiple=64).to(self.device)
        a = [int(x) for x in strategies[s : s + len(chunk)]]
        allowed = torch.zeros(len(chunk), 6, dtype=torch.bool, device=self.device)
        for b, ab in enumerate(a):
            allowed[b, list(FIRST_ALLOWED[ab])] = True
        p1 = self.base.first_state_probs(batch).cpu().numpy()  # [B, 6]
        smp = self.base.sample(batch, self.n_out, generator=gen, first_allowed=allowed).cpu().numpy()  # [n, B, Q]
        for b, ex in enumerate(chunk):
            p_ext = float(p1[b, list(FIRST_ALLOWED[0])].sum() - p1[b, 5])  # 사망 제외 발관 쪽 확률
            outs.append(smp[:, b, : len(ex.query_time)])
            diags.append({"strategy": a[b], "p_extubation_given_H": p_ext,
                          "p_strategy_given_H": float(p1[b, list(FIRST_ALLOWED[a[b]])].sum()),
                          "discard_frac": 0.0, "ess": float(self.n_out), "ess_frac": 1.0, "low_ess": False,
                          "positivity_flag": not (self.positivity[0] <= p_ext <= self.positivity[1]),
                          "failed": False})
    return outs, diags
```

## C.12 Grid 생성과 실제 ABG 시각 판정

【주 12】 보고서 부록 A.2와 B.1. 실제 측정 시각 대신 1시간 grid × 모든 변수를 query로 생성해, 측정 패턴을 통한 미래 정보 누출을 막는다. 또한 같은 생성 표본으로 ABG 기준 event를 그 사례에서 실제로 ABG를 잰 시각에서만 다시 판정해, 관측과 판정 기회(측정 여부와 횟수)를 맞춘 결과를 따로 낸다.

파일: `ventflow/evaluate.py`

```python
def grid_example(ex, n_out_vars: int):
    """실제 관측 질의를 버리고 1시간 격자(+1…+24h) × 모든 출력 변수 질의만 둔 사례(격자 전용 채점).

    실제로 쓸 때는 미래 측정 시각을 모르므로 격자에서 생성한다. 사례의 실제 질의로 생성하면 질의 패턴
    (FiO₂ 기록 여부 = 산소 사용, 퇴실·사망 뒤 질의 없음, 상태가 나쁠 때 잦은 ABG)이 미래 정보를 흘린다.
    """
    t = np.repeat(np.arange(1, HOURS + 1, dtype=np.float32), n_out_vars)
    v = np.tile(np.arange(n_out_vars, dtype=np.int64), HOURS)
    return replace(ex, query_time=t, query_var=v, query_value=np.zeros(len(t), dtype=np.float32))
```

```python
def actual_abg_hours(ex, fs) -> np.ndarray:
    """사례에서 실제로 ABG(pH·PaCO₂·PaO₂)를 잰 시각이 속한 격자 시각 ⌈t⌉(1…24h). 없으면 빈 배열."""
    codes = [fs.out_codes[v] for v in ABG_VARS if v in fs.out_codes]
    t = ex.query_time[np.isin(ex.query_var, codes)].astype(float)
    return np.unique(np.clip(np.ceil(t - 1e-6), 1, HOURS))
```

```python
def score_grid_case(ex, grid, samples: np.ndarray, fs, abg_every: float | None = 6.0, abrupt_info=None
                    ) -> tuple[pd.DataFrame | None, list[dict], dict | None]:
    """격자 전용 채점: grid_example(ex)로 생성한 표본으로 채점한다.

    event·상태는 score_case와 같다. 1차 지표는 실제 측정값을 그 시각이 속한 시간(⌈t⌉시)의 격자 생성값과
    비교한다. 실제 질의로 생성한 점수와 차이가 크면, 흐름이 질의 패턴에 기대고 있다는 뜻이다(격자로 생성하는
    검토 화면의 연속 경로도 같은 영향을 받는다). 측정 시각과 격자 시각이 최대 1시간 다르다.
    """
    g = _generated(grid, samples, fs)
    if g is None:
        return None, [], None
    o = _observed(ex, fs)
    # ABG 기준은 실제 측정 빈도에 맞춘 시각에서만 판정한다(abg_every; None이면 매시간 전부)
    ev_rows, hs = _events_states(ex, g, o, abg_schedule(abg_every) if abg_every else None)
    # 같은 생성 표본을, 그 사례에서 실제로 ABG를 잰 시각에서만 ABG 기준으로 판정한다(event 이름 + _abgobs).
    # 생성은 실제 측정 시각을 보지 않으므로 질의 패턴이 새지 않고, 관측과 판정 기회(측정 여부·횟수)가 같아진다.
    ev_alt = detect_events(g["t"], g["names"], g["ev"], ex.strategy, actual_abg_hours(ex, fs))
    obs_of = {r["event"]: r["observed"] for r in ev_rows}
    for e in ABG_EVENTS:
        gt = ev_alt[e]
        ev_rows.append({"subject_id": ex.group_id, "action": ex.strategy, "event": e + ABGOBS,
                        "p": float(np.mean(gt <= HOURS)) if not np.isnan(gt).all() else np.nan, "observed": obs_of[e]})
    met = query_metrics(g["keep"][:, grid_index(ex, len(fs.out_vars))], o["raw"], o["last"])
    met_df = pd.DataFrame({"subject_id": ex.group_id, "action": ex.strategy, "var": o["names"],
                           "time": ex.query_time, **met})
    if abrupt_info is not None:  # (기준, 이전 값 [V, 2], 실제 s[, 실제 특성 [2V]])
        feat = abrupt_info[3] if len(abrupt_info) > 3 else None
        hs["abrupt"] = abrupt_compare(g, ex.strategy, abrupt_info[1], abrupt_info[2], abrupt_info[0], feat, o)
    return met_df, ev_rows, hs
```

## C.13 Treatment를 지정한 생성(시나리오)

【주 13】 보고서 부록 B.2와 B.2.1. 같은 seed로 treatment만 바꿔 생성해 시나리오끼리 state 경로와 base noise를 공유하게 하고(common random numbers), 사례별로 treatment 중단 시나리오와 유지 시나리오의 생성값 평균 차이('중단 − 유지')와 95% CI를 낸다.

파일: `ventflow/review/scenarios.py`

```python
def generate(f, examples, actions, fixed: list[int] | None, grid: QueryGrid, n: int, seed: int):
    """[B, n, T, V] 원래 단위. fixed: 사례별 처치 범주(24시간 고정) 또는 None(모델이 생성).
    같은 seed면 시나리오끼리 상태 경로·잡음이 같도록 사례를 같은 묶음·순서로 처리한다."""
    model = f.model
    out = np.full((len(examples), n, len(grid.times), len(grid.variables)), np.nan)
    bs = f.batch_size
    try:
        for s in range(0, len(examples), bs):
            chunk = examples[s : s + bs]
            a = actions[s : s + bs]
            for action, cond in ((0, EXTUBATION), (1, MAINTAIN)):
                idx = [k for k, x in enumerate(a) if x == action]
                if not idx:
                    continue
                sub = [chunk[k] for k in idx]
                model.fixed_treat = None if fixed is None else torch.tensor(
                    [[fixed[s + k]] * 24 for k in idx], dtype=torch.long, device=f.device)
                smp = f.sample_examples(sub, grid, cond, n, seed + s + 1000 * action)
                out[[s + k for k in idx]] = smp
    finally:
        model.fixed_treat = None
    return out
```

```python
def summarize(arr: dict[str, np.ndarray], grid: QueryGrid, kind: str) -> tuple[pd.DataFrame, dict]:
    """사례별 표본 평균 → 시나리오별 시간 궤적(사례 평균)과 사례별 차이(중단 − 유지)의 시간대 평균·95% CI."""
    vi = {v: j for j, v in enumerate(grid.variables)}
    means = {}
    for sc, x in arr.items():
        x = x.copy()
        if "death" in vi:  # 사망 뒤 값은 빼고 평균
            dead = x[..., vi["death"]] >= 0.5
            x[dead] = np.nan
        with warnings.catch_warnings():  # 모든 표본이 사망 뒤인 칸은 NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            means[sc] = np.nanmean(x, axis=1)  # [B, T, V]
    rows, traj = [], {}
    for v in KINDS[kind]["vars"]:
        j = vi[v]
        d = means["stop"][:, :, j] - means["keep"][:, :, j]  # [B, T]
        traj[v] = {sc: [None if not np.isfinite(t) else round(float(t), 4)
                        for t in np.nanmean(means[sc][:, :, j], axis=0)] for sc in SCENARIOS}
        for band, (lo, hi) in BANDS.items():
            db = np.nanmean(d[:, lo - 1 : hi], axis=1)
            db = db[np.isfinite(db)]
            m, se = float(db.mean()), float(db.std(ddof=1) / np.sqrt(len(db))) if len(db) > 1 else float("nan")
            keep = np.nanmean(means["keep"][:, lo - 1 : hi, j])
            rows.append({"scenario": kind, "var": v, "band": band, "cases": len(db),
                         "keep_mean": round(float(keep), 4),
                         "stop_mean": round(float(np.nanmean(means["stop"][:, lo - 1 : hi, j])), 4),
                         "natural_mean": round(float(np.nanmean(means["natural"][:, lo - 1 : hi, j])), 4),
                         "diff_stop_minus_keep": round(m, 4),
                         "ci_lo": round(m - 1.96 * se, 4), "ci_hi": round(m + 1.96 * se, 4)})
    return pd.DataFrame(rows), traj
```
