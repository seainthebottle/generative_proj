# 부록 C. 핵심 코드 (각주 포함)

저장소 소스에서 그대로 옮겼다(`python scripts/build_code_appendix.py`로 다시 만든다). 각 묶음 앞의 【주】는 보고서 본문과의 연결이고, 코드 안의 주석·docstring은 구현 의도다.

## C.1 Element-wise conditional affine 변환(EL)

【주 1】 보고서 부록 A.3.3의 EL. Query마다 조건 embedding h로부터 scale과 shift를 만들어 값 y를 변환한다. Log scale을 tanh로 ±3 안에 묶어 inverse가 수치적으로 안정되게 했다.

파일: `ventflow/models/nf.py`

```python
class ConditionalAffine(nn.Module):
    """Conditional affine(elementwise linear transformation): z_k = y_k · exp(s(h_k)) + t(h_k).

    [상목] 이 층의 존재 의의:
      SITA와 Shiesh는 분포의 중심을 옮기지 못하므로, 이 층이 질의별 조건 h_k에 따라 scale과 shift를 준다.
    - Log-scale s는 max_log_scale · tanh(· / max_log_scale)로 [−max_log_scale, max_log_scale]에 묶어 scale이 항상 양수이고 유계가 되게 한다. 그래서 역변환이 항상 존재한다.
    - 원소별 변환이라 Jacobian이 대각이고, log|det| = Σ_k s_k이다.
    - 마지막 층의 가중치를 0으로 초기화해 학습 시작 때는 항등 변환(s = 0, t = 0)이다.
    - Padding 질의는 s = t = 0이라 항등이다.
    """
    def __init__(self, d_model: int, max_log_scale: float = 3.0):
        super().__init__()
        self.max_log_scale = max_log_scale
        self.net = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _params(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """조건 h [B, Q, d] → (log-scale s, shift t), 각각 [B, Q]."""
        raw = self.net(h)
        m = self.max_log_scale
        return m * torch.tanh(raw[..., 0] / m), raw[..., 1]

    def forward(self, y, h, mask):
        """data --> latent (학습): z = y · exp(s) + t와 log|det| = Σ s_k."""
        s, t = self._params(h)
        s = _masked(s, mask)
        t = _masked(t, mask)
        return y * torch.exp(s) + t, s.sum(-1)

    def inverse(self, z, h, mask):
        """latent --> data (생성): y = (z − t) · exp(−s)."""
        s, t = self._params(h)
        s = _masked(s, mask)
        t = _masked(t, mask)
        return (z - t) * torch.exp(-s)
```

## C.2 SITA와 row diagonal dominance

【주 2】 보고서 부록 A.3.3의 SITA. Lower-triangular 행렬이므로 determinant는 대각 원소의 곱이고, inverse는 전진 대입으로 구한다. 이 연구는 각 행의 off-diagonal 절댓값 합을 대각 원소의 ρ = 0.9배 미만으로 묶어(row diagonal dominance), 학습 때보다 긴 grid query 목록을 생성할 때도 inverse가 발산하지 않게 했다(보고서 부록 A.3 표).

파일: `ventflow/models/nf.py`

```python
class SITA(nn.Module):
    """SITA(sorted invertible triangular attention): 질의 사이의 상관관계를 표현하는 선형 flow 층.
    질의 Q개의 값 y ∈ R^Q를 하삼각 행렬 A로 z = A y로 바꾼다. 
    [상목] 이 층의 존재의의:
      각 z_i는 자기 값 y_i와 앞선 질의 값 y_j(j < i)의 가중합이므로, 이 층이 질의 사이의 상관관계를 담당한다.
      (Shiesh·affine은 원소별 함수라 변수간의 상관관계를 만들지 못한다)

    [상목 정리] 설계와 그 이유:
    - A는 조건 h로만 만들고 y는 보지 않는다. 그래야 변환이 y에 대해 선형이라 역변환이 A의 역행렬 하나로 정해진다.
    - A는 하삼각이고 대각 A_ii = softplus(·) + eps > 0이다. 그래서 다음의 좋은 성질이 있다.
        · Diagonal이 모두 양수여서 det A가 0이 되지 않아 가역이다. log|det A| = Σ_i log A_ii로 O(Q)에 계산된다(forward가 돌려주는 logdet).
        · 역변환은 전진 대입(solve_triangular)으로 O(Q²)에 저렴한 비용으로 계산된다. dense 행렬이면 O(Q³)이다.
    - 하삼각 구조는 질의 순서에 의존하므로, 순서를 바꾸면 결과가 달라져 permutation invariance가 깨진다.
      그래서 이 층에 들어오기 전에 ForecastModel._sort_order(models/model.py)가 질의를 (시각, 변수 ID) 순으로 정렬해 순서를 고정한다.
      이 클래스는 정렬된 입력을 가정한다.
    - padding 질의는 대각 1, 비대각 0으로 두어 항등 변환이 되게 하고, logdet에서도 뺀다.

    비대각의 크기 제한(norm = "row", 기본값, 원 논문에서 바꾼 부분):
    - 비대각 점수 w_ij = tanh(q_i · k_j / √d)를 행마다 S_i = Σ_j |w_ij|로 정규화해
        A_ij = ρ · A_ii · w_ij / (1 + S_i)   (j < i)
      로 둔다. 그러면 Σ_j |A_ij| = ρ · A_ii · S_i / (1 + S_i) < ρ · A_ii, 즉 행 대각 우세가 질의 수와 무관하게 성립한다.
    - A = D + N(D = diag(A), N = 비대각)으로 쓰면 D⁻¹A = I + D⁻¹N이고 ‖D⁻¹N‖_∞ < ρ < 1이다. 따라서
      ‖(D⁻¹A)⁻¹‖_∞ ≤ 1/(1 − ρ)이므로, 생성 때 역변환이 값을 키우는 정도가 Q와 무관하게 1/(1 − ρ)로 묶인다.
      학습(Q ≤ 256)보다 훨씬 긴 격자 질의(Q = 336 이상)로 생성해도 표본이 발산하지 않는 이유다.
    - norm = "sqrt"는 이 제약을 넣기 전의 방식으로, 비대각을 행 위치의 제곱근 √i로 나눈다. 행 합이 √i 정도로
      자라 대각 우세가 보장되지 않으므로 긴 질의에서 역변환이 폭주했다(Q ≈ 900에서 표본이 1e16까지 커짐).
      sita_norm이 없는 예전 체크포인트를 읽을 때만 쓴다(encoder.ProFITiConfig).
    """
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
        """조건 h [B, Q, d]로 lower triangular matrix A [B, Q, Q]와 그 diagonal [B, Q]을 만든다."""
        Q = h.shape[1]
        scores = torch.tanh(self.q(h) @ self.k(h).transpose(1, 2) * self.scale)
        idx = torch.arange(Q, device=h.device) 
        strict_lower = idx[:, None] > idx[None, :] 
        pair = mask[:, :, None] & mask[:, None, :] & strict_lower # Q×Q 마스크를 만들고 엄격한 하삼각 부분만 남긴다(padding 질의가 낀 쌍은 제외한다)
        diag = F.softplus(self.diag(h).squeeze(-1)) + self.eps # 대각은 softplus에 통과시켜 무조건 양수를 만든다. 그러면 A가 가역행렬이 된다. eps는 0에 가까운 작은 값으로, logdet 계산에서 log(0) 방지용이다.
        diag = torch.where(mask, diag, torch.ones_like(diag)) # padding 질의는 대각 1, 비대각 0으로 두어 항등 변환이 되게 한다
        w = torch.where(pair, scores, torch.zeros_like(scores))
        # 비대각의 크기 제한(norm = "row", 기본값, 원 논문에서 바꾼 부분):
        if self.norm == "row":
            off = self.rho * diag[..., None] * w / (1.0 + w.abs().sum(-1, keepdim=True))
        else:
            off = w * torch.rsqrt(idx.clamp(min=1).to(h.dtype))[None, :, None]
        return off + torch.diag_embed(diag), diag

    def forward(self, y, h, mask):
        """data --> latent (학습): z = A y와 log|det A| = Σ log A_ii(padding 제외)."""
        A, diag = self.matrix(h, mask)
        z = (A @ y.unsqueeze(-1)).squeeze(-1)
        return z, _masked(torch.log(diag), mask).sum(-1)

    def inverse(self, z, h, mask):
        """latent --> data (생성): A y = z를 전진 대입으로 푼다."""
        A, _ = self.matrix(h, mask)
        return torch.linalg.solve_triangular(A, z.unsqueeze(-1), upper=False).squeeze(-1)
```

## C.3 Shiesh activation

【주 3】 보고서 부록 A.3.3의 Shiesh. ODE ∂v/∂τ = tanh(b·v)의 해로 만든, invertible하고 실수 전체를 덮는 activation이다. Inverse와 log 미분이 닫힌 형태여서 exact log-likelihood 계산에 그대로 들어간다.

파일: `ventflow/models/nf.py`

```python
def _shiesh_core(x: torch.Tensor, c: float) -> torch.Tensor:
    """[상목] Normalizing Flow를 사용하는 ProFiTi의 특성상 activation function은 다음 조건을 만족해야 한다.
      - diffeomorphism (역함수를 사용하므로)
      - f'(x) <> 0 (그래야 log|det ∂z/∂y|가 정의됨)
      - 정의역과 치역이 모두 실수 전체 범위
      - 비선형 (표현력 증대)
    이를 만족하도록 설계된 함수가 Shiesh이다(논문 식 12):
         Shiesh(u; b) = (1/b)·asinh(e^b · sinh(b·u)).
    이 함수는 그 핵심인 g(x; c) = asinh(e^c · sinh(x))를 계산한다. Shiesh 클래스는 x = b·u, c = b로 부른 뒤
    b로 나누며, 이 코드에서 b = 1로 고정되어 있으므로 Shiesh(u) = asinh(e · sinh(u))이다. g는 다음 성질을 가진다:
    - 역함수: g⁻¹(x; c) = asinh(e^-c · sinh(x)) = g(x; -c). 그래서 Shiesh.inverse는 같은 함수에 c = -b를 넣는다.
    - |x|가 작으면 g(x; c) ≈ e^c · sinh(x)이고, |x|가 크면 g(x; c) ≈ sign(x)·(|x| + c)이다.
    - |x| > _SHIESH_THRESHOLD이면 sinh가 overflow해 엉뚱한 결과가 나오지 않도록 정확한 식 대신 sign(x)·(|x| + c)를 쓴다."""
    xc = x.clamp(-_SHIESH_THRESHOLD, _SHIESH_THRESHOLD) # |x|가 큰 경우 overflow를 막기 위해 제한
    exact = torch.asinh(math.exp(c) * torch.sinh(xc))
    approx = torch.sign(x) * (x.abs() + c)
    return torch.where(x.abs() <= _SHIESH_THRESHOLD, exact, approx)
```

```python
def _shiesh_log_derivative(x: torch.Tensor, c: float) -> torch.Tensor:
    """g(x; c) = asinh(e^c · sinh(x))의 로그 미분(flow의 log|det|에 들어간다).
       g'(x) = e^c · cosh(x) / sqrt(1 + e^(2c) · sinh²(x))이므로
       log g'(x) = c + log(cosh(x)) − 0.5·log(1 + e^(2c) · sinh²(x)).
    |x| > _SHIESH_THRESHOLD에서는 g'(x) → 1이므로 0을 돌려준다(_shiesh_core의 근사 구간과 같다)."""
    xc = x.clamp(-_SHIESH_THRESHOLD, _SHIESH_THRESHOLD)
    exact = c + torch.log(torch.cosh(xc)) - 0.5 * torch.log1p(math.exp(2 * c) * torch.sinh(xc) ** 2)
    return torch.where(x.abs() <= _SHIESH_THRESHOLD, exact, torch.zeros_like(x))
```

```python
class Shiesh(nn.Module):
    """
    Shiesh 함수를 이용한 forward와 inverse를 구현한 클래스
    [상목] 이 층의 존재의의:
      다른 두 층은 선형변환으로 비선형 표현력이 부족하다. Shiesh는 원소별 비선형 변환으로 분포를 휘게 한다.
    """
    def __init__(self, b: float = 1.0):
        super().__init__()
        self.b = b

    def forward(self, u, h, mask):
        """ data  --> latent (학습)"""
        b = self.b
        v = _shiesh_core(b * u, b) / b
        # [저자] logdet은 NF에서 change of variables 공식으로 log|det ∂z/∂y|에 들어간다. Shiesh는 원소별로 계산하므로 logdet = Σ log g'(u_k; b)이다.
        logdet = _masked(_shiesh_log_derivative(b * u, b), mask).sum(-1)
        return torch.where(mask, v, u), logdet # [상목] log determinant도 리턴한다.

    def inverse(self, v, h, mask):
        """ latent --> data (생성)"""
        b = self.b
        u = _shiesh_core(b * v, -b) / b
        return torch.where(mask, u, v)
```

## C.4 Conditional triangular flow(profiti-block을 쌓은 f⁻¹)

【주 4】 보고서 부록 A.3.3의 profiti-block. EL → SITA → Shiesh block을 쌓고 끝에 EL을 하나 더 둔다. forward는 데이터 y를 base noise z로 보내며 z와 log-determinant를 돌려주고, inverse는 z에서 y를 만드는 생성 방향이다.

파일: `ventflow/models/nf.py`

```python
class ConditionalTriangularFlow(nn.Module):
    """[상목] profiti-block은 [1] ConditionalAffine → [2] SITA → [3] Shiesh를 n_flow_blocks개 쌓고, 마지막에 ConditionalAffine을 하나 더 둔 conditional triangular flow이다.
    - forward는 각 층의 log|det|를 더해 change-of-variables 공식(논문 식 3)에 쓸 전체 log|det ∂z/∂y|를 만든다.
    - inverse는 층을 거꾸로 따라가며 각 층의 inverse를 적용한다.
    논문 식 15의 블록은 Shiesh(EL(SITA(y)))로 SITA가 먼저지만, 이 구현은 affine을 SITA 앞에 둔다. 블록을 쌓으면
    affine → SITA → Shiesh → affine → … 로 세 층이 번갈아 놓이는 점은 같다."""
    def __init__(self, cfg: ProFITiConfig):
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(cfg.n_flow_blocks):
            # [저자] 3개 층을 하나의 블록으로 쌓는다. affine → SITA → Shiesh 순서로 쌓는다.
            # 논문 식 15의 블록은 Shiesh(EL(SITA(y)))로 SITA가 먼저지만, 이 구현은 affine을 SITA 앞에 둔다. 블록을 쌓으면
            # affine → SITA → Shiesh → affine → … 로 세 층이 번갈아 놓이는 점은 같다.
            layers += [
                ConditionalAffine(cfg.d_model),
                SITA(cfg.d_model, cfg.d_attn, norm=cfg.sita_norm, rho=cfg.sita_rho),
                Shiesh(),
            ]
        layers.append(ConditionalAffine(cfg.d_model))
        self.layers = nn.ModuleList(layers)

    def forward(self, y, h, mask):
        """[상목] 데이터 → 잠재 (z, log|det ∂z/∂y|)를 돌려준다."""
        logdet = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
        y = _masked(y, mask)
        for layer in self.layers:
            y, ld = layer(y, h, mask)
            logdet = logdet + ld
        return y, logdet

    def inverse(self, z, h, mask):
        """[상목] 잠재 → 데이터"""
        z = _masked(z, mask)
        for layer in reversed(self.layers):
            z = layer.inverse(z, h, mask)
        return z
```

## C.5 Log-likelihood의 분해와 NF의 exact density

【주 5】 보고서 2장과 부록 A.2의 분해 log p(Y|H,a) = log p(S|H,a) + log p(T|S,H,a) + log p(Y_cont|S,T,H,a)를 구현한다. 세 성분(state 경로, treatment 경로, 연속 임상 변수)의 log-likelihood를 따로 계산하므로 epoch도 성분별로 고른다. 연속 임상 변수 생성기가 FM이면 그 성분의 log-likelihood 자리에 CFM loss의 −½배를 넣는다. ProFITiFlow.log_density는 보고서 부록 A.3.2 식 3의 change-of-variables 공식이다.

파일: `ventflow/models/model.py`, `ventflow/models/nf.py`

```python
def log_prob_parts(self, batch: ForecastBatch) -> dict[str, torch.Tensor]:
    """사례별 로그우도 성분: flow(연속 질의, 이산 사슬이 없으면 전부)와 path(상태 사슬), 각 개수.
    FM이면 flow 자리는 CFM 손실의 −½배다(models/fm.py). 학습 중 cfg_drop이면 흐름 쪽 조건(전략·상태 경로·
    처치 경로)을 그 확률로 뺀다(NF·FM 공통). 상태·처치 사슬은 전용 인코더로 늘 전략을 본다."""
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
    gen = None if self.training else torch.Generator().manual_seed(0)  # FM 검증 손실은 같은 τ·z로(NF는 안 씀)
    out["flow"] = self.flow.loss(y, h, fmask, time=c["time"], var=c["var"], anchor=batch.anchor, generator=gen)
    out["flow_n"] = fmask.sum(-1)
    return out
```

```python
def log_density(self, y: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor) -> torch.Tensor:
    """log p(y | h) = Σ_k log N(z_k; 0, 1) + log|det ∂z/∂y| [N](fmask 밖 제외)."""
    z, logdet = self(y, h, fmask)
    return _masked(-0.5 * (z**2 + _LOG_2PI), fmask).sum(-1) + logdet
```

## C.6 Generative order: state → treatment → 연속 임상 변수

【주 6】 보고서 3장과 부록 B.4에서 treatment 지정 생성이 실패한 원인이 이 순서에 있다. 모델은 24시간 respiratory support state 경로를 먼저 뽑고, 그 경로를 조건으로 treatment 경로를 뽑은 뒤, 마지막으로 같은 시각의 treatment를 조건으로 연속 임상 변수를 생성한다. 그래서 treatment를 지정해도 state 경로는 바뀌지 않고, 연속 임상 변수는 그 treatment를 받은 환자 집단으로 conditioning될 뿐이다(intervention이 아니다).

파일: `ventflow/models/model.py`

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
    y = self.flow.decode(z, hc, fmask, time=time, var=var, anchor=self._expand(batch.anchor, n),
                         h_null=h_null, w=self.cfg_w)
    if h_null is not None:  # NF만 밀도 비를 낸다(FM은 decode의 속도 결합으로 이미 guidance했다)
        r = self.flow.guidance_log_ratio(y, hc, h_null, fmask)
        self.last_log_ratio = None if r is None else r.reshape(n, B)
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

【주 8】 시간별 treatment를 4개 범주(sedative 지속 주입 여부 + 2 × vasopressor 사용 여부로 부호화)로 뽑는다. fixed를 주면 그 시각의 treatment를 지정한 값으로 고정한다(보고서 부록 B.3의 treatment 지정 생성).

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

【주 9】 보고서 2장과 부록 A.4의 FM. Noise z와 데이터 y를 잇는 직선 경로 y_τ = (1−τ)z + τy 위에서 목표 속도 y − z를 regression으로 배우고, 생성할 때는 midpoint method로 적분한다. 조건을 모두 가린 embedding h_null을 주면 classifier-free guidance로 v_∅ + w(v_c − v_∅)를 쓴다(v_c: 조건부 velocity, v_∅: 조건 없는 velocity). FMGenerator는 base noise 변환과 중심 μ의 빼기·더하기를 학습(loss)과 생성(decode)에 같이 적용한다.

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
def cfm_loss(field: nn.Module, y: torch.Tensor, h: torch.Tensor, mask: torch.Tensor,
             generator: torch.Generator | None = None, noise=None) -> torch.Tensor:
    """사례별 CFM 손실의 합. -1/2·Σ_k ‖v_θ(y_τ, τ; h)_k − (y_k − z_k)‖² (연속 질의만).
    y: [N, Q] 연속 질의, h: [N, Q, d] 조건, mask: [N, Q] bool(연속 질의), generator: 난수 생성기,
    noise: 독립 표준 정규 [N, Q] → base noise z로 바꾸는 함수(상관 base noise, fm_noise = "gp"). None이면 z = 독립 N(0, I)
    field가 aux_loss를 가지면(MixVelocityField) 평균 head의 제곱 오차도 같은 −½배로 더한다.
    """
    N = y.shape[0]
    tau = torch.rand(N, generator=generator).to(y.device, y.dtype) # τ ~ U(0, 1)
    z = torch.randn(y.shape, generator=generator).to(y.device, y.dtype) # z ~ N(0, I)
    if noise is not None:
        z = noise(z)  # z ~ N(0, Σ): Σ는 질의 시각·변수로만 정해진다
    y0 = torch.where(mask, y, torch.zeros_like(y)) # padding 질의는 0으로 두어 항등 변환이 되게 한다
    yt = (1 - tau[:, None]) * z + tau[:, None] * y0 # y_τ = (1 − τ)·z + τ·y
    v = field(torch.where(mask, yt, torch.zeros_like(yt)), tau, h, mask) # v_θ(y_τ, τ; h)
    err = torch.where(mask, (v - (y0 - z)) ** 2, torch.zeros_like(v)) # 연속 질의만 제곱 오차를 계산
    total = err.sum(-1)
    if hasattr(field, "aux_loss"):
        total = total + field.aux_loss(y0, h, mask)
    return -0.5 * total
```

```python
@torch.no_grad()
def integrate(field: nn.Module, z: torch.Tensor, h: torch.Tensor, mask: torch.Tensor, steps: int = 16,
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

```python
def loss(self, y: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, time: torch.Tensor | None = None,
         var: torch.Tensor | None = None, anchor: torch.Tensor | None = None,
         generator: torch.Generator | None = None) -> torch.Tensor:
    """사례별 −½·CFM 손실 [N]. y − μ 공간에서 배운다. generator를 주면 τ·z를 그것으로 뽑는다(검증 손실 고정)."""
    mu = self.prior_mean(anchor, var)
    return cfm_loss(self.field, y if mu is None else y - mu, h, fmask, generator,
                    lambda eps: self.base_noise(eps, time, var, fmask))
```

```python
def decode(self, z: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, time: torch.Tensor | None = None,
           var: torch.Tensor | None = None, anchor: torch.Tensor | None = None,
           h_null: torch.Tensor | None = None, w: float = 1.0) -> torch.Tensor:
    """독립 표준 정규 z [N, Q] → base noise → ODE 적분(y − μ 공간) → μ를 더한 연속 질의 값 [N, Q]."""
    y = integrate(self.field, self.base_noise(z, time, var, fmask), h, fmask, self.steps, h_null, w)
    mu = self.prior_mean(anchor, var)
    return y if mu is None else y + torch.where(fmask, mu, torch.zeros_like(mu))
```

## C.10 Classifier guidance

【주 10】 보고서 2장의 classifier guidance. 결정 없이 학습한 모델에서 뽑은 proposal 표본 중 첫 시각 state가 결정 a와 모순되는 표본을 버리고(filter), 남은 표본을 classifier 확률로 importance resampling한다. 보고서 부록 B.4에서 classifier guidance가 보인 개선은 대부분 이 filter에서 왔다.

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
        logit = logit + self.logit_shift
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

【주 12】 보고서 부록 A.2와 B.2. 실제 측정 시각 대신 1시간 grid × 모든 변수를 query로 생성해, 측정 패턴을 통한 미래 정보 누출을 막는다. 또한 같은 생성 표본으로 ABG 기준 event를 그 사례에서 실제로 ABG를 잰 시각에서만 다시 판정해, 관측과 판정 기회(측정 여부와 횟수)를 맞춘 결과를 따로 낸다.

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
def score_grid_case(ex, grid, samples: np.ndarray, fs, abg_every: float | None = 6.0, abrupt_info=None, lvr=None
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
    hs["pairs"] = case_pairs(g, o)  # 관측 짝의 사례·시간에서 생성(⌈t⌉시 격자 값)과 비교
    # 같은 생성 표본을, 그 사례에서 실제로 ABG를 잰 시각에서만 ABG 기준으로 판정한다(event 이름 + _abgobs).
    # 생성은 실제 측정 시각을 보지 않으므로 질의 패턴이 새지 않고, 관측과 판정 기회(측정 여부·횟수)가 같아진다.
    ev_alt = detect_events(g["t"], g["names"], g["ev"], ex.strategy, actual_abg_hours(ex, fs))
    obs_of = {r["event"]: r["observed"] for r in ev_rows}
    for e in ABG_EVENTS:
        gt = ev_alt[e]
        ev_rows.append({"subject_id": ex.group_id, "action": ex.strategy, "event": e + ABGOBS,
                        "p": float(np.mean(gt <= HOURS)) if not np.isnan(gt).all() else np.nan, "observed": obs_of[e]})
    met = query_metrics(g["keep"][:, grid_index(ex, len(fs.out_vars))], o["raw"], o["last"], _lvr(o, lvr))
    met_df = pd.DataFrame({"subject_id": ex.group_id, "action": ex.strategy, "var": o["names"],
                           "time": ex.query_time, "gap": o["gap"], **met})
    if abrupt_info is not None:  # (기준, 이전 값 [V, 2], 실제 s[, 실제 특성 [2V]])
        feat = abrupt_info[3] if len(abrupt_info) > 3 else None
        hs["abrupt"] = abrupt_compare(g, ex.strategy, abrupt_info[1], abrupt_info[2], abrupt_info[0], feat, o)
    return met_df, ev_rows, hs
```

## C.13 Treatment를 지정한 생성(시나리오)

【주 13】 보고서 부록 B.4와 B.4.1. 같은 seed로 treatment만 바꿔 생성해 시나리오끼리 state 경로와 base noise를 공유하게 하고(common random numbers), 사례별로 treatment 중단 시나리오와 유지 시나리오의 생성값 평균 차이('중단 − 유지')와 95% CI를 낸다.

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

## C.14 FM의 query별 중심과 잔차 mixing

【주 14】 보고서 2장과 부록 A.4. 분포의 중심은 query 자신의 값과 조건만 보는 pointwise 네트워크 g가 정하고, query 사이의 상관은 평균 head m으로 중심을 뺀 잔차에 거는 유계 선형 mixing이 맡는다. 측정 패턴은 mixing 계수에만 들어가고 평균이 0인 잔차에 곱해지므로 분포의 중심을 옮기지 못한다(부록 A.4.1). 출력 head는 0으로 초기화해 학습 시작 때 생성이 항등이다.

파일: `ventflow/models/fm.py`

```python
class MixVelocityField(nn.Module):
    """v_θ(y_τ, τ; h)_k = g(y_τ,k, τ, h_k) + c(h_k, τ) · Σ_{j≠k} α_kj(h, τ) · (y_τ,j − τ·m(h_j)).

    - g: pointwise 잔차 MLP(fm_layers개 블록). 자기 질의만 보므로 측정 패턴을 보지 않는다. 분포의 중심을 정한다.
    - m: 평균 head. h_j만 보고 y_j의 조건부 평균을 회귀로 배운다(aux_loss). mixing 안에서는 gradient를 끊는다.
    - α: SITA처럼 tanh 점수를 행마다 1 + Σ|점수|로 나눠 Σ_j |α_kj| < 1로 묶은 mixing 계수. 다른 질의의 존재는
      여기에만 들어간다. 정규분포 목표의 최적 속도는 y_τ에 대해 선형이므로, 선형 mixing으로 상관을 표현할 수 있다.
    - c: 질의별 mixing 세기(h_k, τ의 선형 head).
    출력 head(g의 마지막 층과 c)는 0으로 초기화해 학습 시작 때 속도가 0이다(생성이 항등).
    """

    def __init__(self, cfg: ProFITiConfig):
        super().__init__()
        d = cfg.d_model
        self.y_in = nn.Linear(1, d)
        self.tau = TauEncoding(d)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.dim_ff), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.dim_ff, d))
            for _ in range(int(getattr(cfg, "fm_layers", 3)))
        )
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.mean = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        d_attn = int(getattr(cfg, "d_attn", 32))
        self.q = nn.Linear(d, d_attn)
        self.k = nn.Linear(d, d_attn)
        self.scale = 1.0 / math.sqrt(d_attn)
        self.mix_gain = nn.Linear(d, 1)
        for lin in (self.out[1], self.mix_gain):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def mean_of(self, h: torch.Tensor) -> torch.Tensor:
        """m(h_k): 질의별 조건부 평균 [N, Q]. h_k만 본다."""
        return self.mean(h).squeeze(-1)

    def aux_loss(self, y: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """평균 head의 사례별 제곱 오차 합 [N](연속 질의만)."""
        err = (self.mean_of(h) - y) ** 2
        return torch.where(mask, err, torch.zeros_like(err)).sum(-1)

    def forward(self, y: torch.Tensor, tau: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """y [N, Q], tau [N], h [N, Q, d], mask [N, Q](True = 연속 질의) → v [N, Q](mask 밖은 0)."""
        te = self.tau(tau).unsqueeze(1)  # [N, 1, d]
        x = h + self.y_in(y.unsqueeze(-1)) + te
        for blk in self.blocks:
            x = x + blk(x)
        g = self.out(x).squeeze(-1)  # pointwise: 자기 질의만 본다
        hc = h + te
        w = torch.tanh(self.q(hc) @ self.k(hc).transpose(1, 2) * self.scale)  # [N, Q, Q]
        Q = h.shape[1]
        off_diag = ~torch.eye(Q, dtype=torch.bool, device=h.device)
        pair = mask[:, :, None] & mask[:, None, :] & off_diag
        w = torch.where(pair, w, torch.zeros_like(w))
        alpha = w / (1.0 + w.abs().sum(-1, keepdim=True))  # Σ_j |α_kj| < 1
        r = y - tau[:, None] * self.mean_of(h).detach()  # 잔차: 평균 head로 중심을 뺀다
        r = torch.where(mask, r, torch.zeros_like(r))
        mix = (alpha @ r.unsqueeze(-1)).squeeze(-1)
        v = g + self.mix_gain(hc).squeeze(-1) * mix
        return torch.where(mask, v, torch.zeros_like(v))
```

## C.15 GP base noise와 모수 추정

【주 15】 보고서 부록 A.4·B.2.1과 부록 A.4.3. 변수마다 시간 커널 K_w = ρ_w + (1 − ρ_w)·exp(−|Δt|/ℓ_w)의 독립 GP를 같은 시각 변수 간 상관 행렬 R의 대칭 제곱근 M = R^½로 섞은 공분산 Σ_w M[v_k, w]·M[v_j, w]·K_w(Δt)(linear model of coregionalization)의 Cholesky 인수로 독립 noise를 변환한다. 공분산은 query의 시각·변수로만 정해져 학습(cfm_loss)과 생성(integrate 앞)에서 같은 함수를 쓴다. ρ_v·ℓ_v는 학습 전에 직전 모델의 평균 head 잔차에서 같은 변수 짝의 상관을 시간 차이별로 모아 맞춘다(아래 fit_curve).

파일: `ventflow/models/fm.py`

```python
def gp_covariance(time: torch.Tensor, var: torch.Tensor, mask: torch.Tensor, rho: torch.Tensor,
                  ell: torch.Tensor, nugget: torch.Tensor | None = None, jitter: float = GP_JITTER,
                  mix: torch.Tensor | None = None) -> torch.Tensor:
    """상관 base noise의 공분산 [N, Q, Q].

    time [N, Q](h), var [N, Q](변수 번호), mask [N, Q](True = 흐름 질의), rho·ell [V](변수별 공통 성분 비율, AR(1)
    시간 척도 h), nugget [V](η_v, None이면 0). 같은 변수의 서로 다른 흐름 질의끼리
    K = (1 − η_v)·[ρ_v + (1 − ρ_v)·exp(−|Δt|/ℓ_v)], 대각 1, 그 밖의 짝은 0, mask 밖 질의는 단위 행렬 행이다.
    반환 Σ = (1 − δ)·K + δ·I(대각 1). K는 (1 − η)·(상수 커널 + 지수 커널) + η·I라 양의 준정부호다.
    mix [V, V](M = R^½, 행 노름 1)를 주면 흐름 질의의 모든 짝에 대해 K = Σ_w M[v_k, w]·M[v_j, w]·K_w(Δt)
    (linear model of coregionalization). K_w는 변수 w의 위 커널(nugget 포함, 대각 1)이다.
    """
    v = var.clamp(0, rho.shape[0] - 1)
    dt = (time[:, :, None] - time[:, None, :]).abs()
    eye = torch.eye(time.shape[1], dtype=dt.dtype, device=dt.device).expand_as(dt)
    both = mask[:, :, None] & mask[:, None, :]

    def kernel(r, l, nug):  # r·l·nug: 짝마다 쓸 변수의 모수 [N, Q, Q] 또는 스칼라
        k = r + (1 - r) * torch.exp(-dt / l)
        return k if nug is None else torch.where(eye > 0, k, k * (1 - nug))

    if mix is None:
        pair = (var[:, :, None] == var[:, None, :]) & both
        rv, lv = rho[v][:, :, None], ell[v][:, :, None]
        k = kernel(rv, lv, None if nugget is None else nugget[v][:, :, None])
    else:
        pair = both
        k = torch.zeros_like(dt)
        for w in range(mix.shape[1]):  # Σ_w m_w m_wᵀ ∘ K_w
            m = mix[v, w]  # [N, Q]
            if not torch.any(m != 0):
                continue
            kw = kernel(rho[w], ell[w], None if nugget is None else nugget[w])
            k = k + m[:, :, None] * m[:, None, :] * kw
    k = torch.where(pair, k, torch.zeros_like(k))
    return torch.where(pair, (1 - jitter) * k, torch.zeros_like(k)) + jitter * eye * pair + eye * ~pair
```

```python
def coregionalization_mix(R: torch.Tensor) -> torch.Tensor:
    """변수 간 상관 행렬 R(대각 1, 대칭 양의 준정부호) → 대칭 제곱근 M = R^½. M Mᵀ = R이라 M의 행 norm은 1이다."""
    lam, U = torch.linalg.eigh(R.double())
    return (U @ torch.diag(lam.clamp_min(0).sqrt()) @ U.T).to(R.dtype)
```

```python
def correlated_noise(eps: torch.Tensor, time: torch.Tensor, var: torch.Tensor, mask: torch.Tensor,
                     rho: torch.Tensor, ell: torch.Tensor, nugget: torch.Tensor | None = None,
                     mix: torch.Tensor | None = None) -> torch.Tensor:
    """독립 표준 정규 eps [N, Q] → z = L·eps, L은 gp_covariance의 Cholesky 인수(mask 밖은 eps 그대로).

    생성에서는 한 사례의 표본 n개가 같은 (time, var, mask)를 가지므로 서로 다른 행만 분해한다.
    가능하면 float64로 분해한다(MPS는 float32).
    """
    key = torch.cat([time, var.to(time.dtype), mask.to(time.dtype)], dim=-1)
    uniq, inv = torch.unique(key, dim=0, return_inverse=True)
    Q = time.shape[1]
    dt = torch.float32 if eps.device.type == "mps" else torch.float64
    sig = gp_covariance(uniq[:, :Q].to(dt), uniq[:, Q:2 * Q].long(), uniq[:, 2 * Q:] > 0.5, rho.to(dt), ell.to(dt),
                        None if nugget is None else nugget.to(dt), mix=None if mix is None else mix.to(dt))
    L = torch.linalg.cholesky(sig)[inv]  # [N, Q, Q]
    return (L @ eps.to(dt).unsqueeze(-1)).squeeze(-1).to(eps.dtype)
```

## C.16 GP base noise 모수의 맞춤

【주 16】 C.15의 ρ_w·ℓ_w와 변수 간 상관 행렬 R을 정하는 함수. 잔차를 변수별로 표준화한 뒤 같은 사례·같은 변수 query 짝의 상관을 시간 차이 구간별로 모으고, 짝 수 가중 최소제곱 격자 탐색으로 곡선을 맞춘다. R은 같은 사례에서 0.5시간 안에 잰 서로 다른 변수 짝의 잔차 상관으로 만들고 대각 1인 양의 정부호로 고친다(보고서 부록 A.4).

파일: `ventflow/fit_fm_noise.py`

```python
def pair_table(cases: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n_vars: int) -> dict[int, list[dict]]:
    """사례별 (time, var, e)(흐름 질의만, e 유한) → 변수 번호 → Δt 구간별 {dt(평균), corr, n}.

    잔차는 변수마다 전체 평균·SD로 표준화한 뒤, 같은 사례·같은 변수의 서로 다른 질의 짝(순서 없는 짝)을 모은다.
    """
    mean, sd = _standardize(cases, n_vars)
    nb = len(DT_EDGES) - 1
    acc = np.zeros((n_vars, nb, 7))  # n, Σdt, Σx, Σy, Σx², Σy², Σxy
    for t, var, e in cases:
        for v in np.unique(var):
            m = var == v
            if m.sum() < 2:
                continue
            tv, zv = t[m], (e[m] - mean[v]) / sd[v]
            i, j = np.triu_indices(len(tv), k=1)
            dt = np.abs(tv[i] - tv[j])
            b = np.searchsorted(DT_EDGES, dt, side="left") - 1  # (lo, hi]
            ok = (b >= 0) & (b < nb) & (dt > 0)
            b, dt, x, y = b[ok], dt[ok], zv[i][ok], zv[j][ok]
            for col, val in ((0, np.ones_like(dt)), (1, dt), (2, x), (3, y), (4, x * x), (5, y * y), (6, x * y)):
                np.add.at(acc[v, :, col], b, val)
    out = {}
    for v in range(n_vars):
        rows = []
        for k in range(nb):
            n, sdt, sx, sy, sxx, syy, sxy = acc[v, k]
            if n < 2:
                continue
            mx, my = sx / n, sy / n
            vx, vy = sxx / n - mx * mx, syy / n - my * my
            if vx <= 0 or vy <= 0:
                continue
            rows.append({"dt": sdt / n, "corr": (sxy / n - mx * my) / np.sqrt(vx * vy), "n": int(n)})
        out[v] = rows
    return out
```

```python
def fit_curve(rows: list[dict], min_pairs: int, nugget: bool = True) -> dict:
    """Δt 구간별 상관 → η, ρ, ℓ(짝 수 가중 최소제곱, 격자 탐색). 짝이 모자라면 INDEPENDENT."""
    n = np.array([r["n"] for r in rows], float)
    if not len(rows) or n.sum() < min_pairs:
        return dict(INDEPENDENT, fallback=True, pairs=int(n.sum()))
    dt = np.array([r["dt"] for r in rows])
    c = np.clip(np.array([r["corr"] for r in rows]), -0.99, 0.999)
    base = RHO_GRID[:, None, None] + (1 - RHO_GRID[:, None, None]) * np.exp(-dt[None, None, :] / ELL_GRID[None, :, None])
    ng = NUG_GRID if nugget else NUG_GRID[:1]
    pred = (1 - ng[:, None, None, None]) * base[None]  # [η, ρ, ℓ, 구간]
    sse = (n * (pred - c) ** 2).sum(-1)
    a, b, k = np.unravel_index(np.argmin(sse), sse.shape)
    rmse = float(np.sqrt(sse[a, b, k] / n.sum()))
    return {"nugget": float(ng[a]), "rho": float(RHO_GRID[b]), "ell": float(ELL_GRID[k]), "fallback": False,
            "pairs": int(n.sum()), "rmse": round(rmse, 4)}
```

```python
def cross_pair_table(cases: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n_vars: int) -> dict[tuple[int, int], list[dict]]:
    """사례별 (time, var, e) → 변수 짝 (v, w)(v < w) → Δt 구간별 {dt, corr, n}. 같은 사례의 서로 다른 변수 짝, Δt ≤ 6h."""
    mean, sd = _standardize(cases, n_vars)
    nb = len(XDT_EDGES) - 1
    acc = np.zeros((n_vars * n_vars, nb, 7))
    for t, var, e in cases:
        z = (e - mean[var]) / sd[var]
        i, j = np.nonzero((var[:, None] < var[None, :]))
        if not len(i):
            continue
        dt = np.abs(t[i] - t[j])
        b = np.searchsorted(XDT_EDGES, dt, side="left") - 1
        ok = (b >= 0) & (b < nb)
        i, j, dt, b = i[ok], j[ok], dt[ok], b[ok]
        key = var[i] * n_vars + var[j]
        x, y = z[i], z[j]
        for col, val in ((0, np.ones_like(dt)), (1, dt), (2, x), (3, y), (4, x * x), (5, y * y), (6, x * y)):
            np.add.at(acc[:, :, col], (key, b), val)
    out = {}
    for key in range(n_vars * n_vars):
        v, w = divmod(key, n_vars)
        if v >= w:
            continue
        rows = []
        for k in range(nb):
            n, sdt, sx, sy, sxx, syy, sxy = acc[key, k]
            if n < 2:
                continue
            mx, my = sx / n, sy / n
            vx, vy = sxx / n - mx * mx, syy / n - my * my
            if vx <= 0 or vy <= 0:
                continue
            rows.append({"dt": sdt / n, "corr": (sxy / n - mx * my) / np.sqrt(vx * vy), "n": int(n)})
        if rows:
            out[(v, w)] = rows
    return out
```

```python
def fit_cross(table: dict[tuple[int, int], list[dict]], n_vars: int, min_pairs: int) -> dict:
    """같은 시각 구간(Δt ≤ 0.5h)의 변수 간 잔차 상관 → R(대각 1, 양의 정부호). 짝이 min_pairs보다 적은 변수 짝은 0.

    고유값을 MIN_EIG 아래로 내려가지 않게 고친 뒤 대각을 1로 다시 맞춘다. amp는 고치기 전의 같은 시각 상관이다.
    """
    C = np.eye(n_vars)
    amp = {}
    for (v, w), rows in table.items():
        first = [r for r in rows if r["dt"] <= XDT_EDGES[1]]
        if not first or first[0]["n"] < min_pairs:
            continue
        a = float(np.clip(first[0]["corr"], -0.95, 0.95))
        amp[(v, w)] = a
        C[v, w] = C[w, v] = a
    lam, U = np.linalg.eigh(C)
    if lam.min() < MIN_EIG:
        C = U @ np.diag(np.maximum(lam, MIN_EIG)) @ U.T
        d = np.sqrt(np.diag(C))
        C = C / d[:, None] / d[None, :]
    return {"matrix": C, "amp": amp}
```
