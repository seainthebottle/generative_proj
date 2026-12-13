# 부록 C. 핵심 코드 (각주 포함)

저장소 소스에서 핵심만 그대로 옮겼다(`python scripts/build_code_appendix.py`로 다시 만든다). 주요 구성 요소별로 묶었고, 묶음과 항목 앞의 【주】는 보고서 본문과의 연결, 코드 안의 주석·docstring은 구현 의도다. 전체 코드는 저장소에 있다.

## C.1 전체 모델 구성: 학습 목적의 분해와 생성 순서

【주 C.1】 보고서 2장과 부록 A.2. NF와 FM은 이 골격(ForecastModel)을 함께 쓰고 연속 임상 변수 generator만 다르다(C.2, C.3).

### C.1.1 Log-likelihood의 분해

【주 C.1.1】 log p(Y|H,a) = log p(S|H,a) + log p(T|S,H,a) + log p(Y_cont|S,T,H,a)를 구현한다. 세 성분(state 경로, treatment 경로, 연속 임상 변수)의 log-likelihood를 따로 계산하므로 epoch도 성분별로 고른다. 연속 임상 변수 generator가 FM이면 그 자리에 CFM loss의 -1/2배를 넣는다(C.3.1).

파일: `ventflow/models/model.py`

```python
def log_prob_parts(self, batch: ForecastBatch) -> dict[str, torch.Tensor]:
    """[상목] 학습 손실을 계산하고 검증에서 어디가 잘 맞는지 확인할 수 있도록, 모델이 실제 경과를 얼마나 잘 설명하는지 연속값·상태 경로·처치 경로·급변 점수별로 평가한다.

    모든 반환 텐서의 모양은 [B]이며, 각 점수의 항 수는 같은 이름에 `_n`을 붙인 키에 저장한다.
    - `flow`는 generator가 담당하는 질의의 점수다.
      NF는 log-likelihood, FM은 CFM loss에 −½을 곱한 값을 반환한다.
    - `path`, `treat`, `abrupt`는 각각 상태 경로, 처치 경로, 급변 점수의 log-likelihood다.
      각 성분은 해당 모델 옵션을 사용할 때 반환한다.
    """
    # 생성 시 classifier-free guidance에 필요한 두 예측을 만들 수 있도록, 연속값 generator를 전략과 상태·처치 경로를 아는 경우와 모르는 경우 모두에서 학습한다.
    # 예를 들어 cfg_drop이 0.1이면 학습 사례마다 10% 확률로 이 정보를 generator에 전달할 때 가린다.
    # 선택된 사례의 전략 ID를 -1(모름)로 바꾼 배치를 연속값 generator의 인코더에 넘긴다.
    fb, drop = batch, None
    if self.training and getattr(self.cfg, "cfg_drop", 0.0) > 0: # [상목] CFG drop이 0보다 크게 지정된 경우만 작동
        drop = torch.rand(batch.batch_size, device=batch.strategy.device) < self.cfg.cfg_drop
        fb = replace(batch, strategy=torch.where(drop, torch.full_like(batch.strategy, -1), batch.strategy))
    # 같은 사례에서 generator에 전달할 상태·처치 경로의 24개 시각을 모두 -1로 가린다.
    unk = lambda x: x if drop is None else torch.where(drop.unsqueeze(-1), torch.full_like(x, -1), x)  # noqa: E731

    # Generator가 실제 관측값을 평가할 수 있도록 각 질의의 조건과 관측값을 같은 순서로 맞춘다.
    # Generator가 맡은 관측값만 점수에 반영하도록 패딩과 상태 사슬이 담당하는 질의는 제외한다.
    c = self.condition(fb)
    y = torch.gather(batch.query_value, 1, c["perm"])
    fmask = self.flow_mask(c["var"], c["mask"])
    h = c["h"]
    out = {}
    if self.cfg.discrete_states:
        path = batch.state_path
        if path.shape != (batch.batch_size, N_HOURS):
            raise ValueError("이산 상태 사슬 모델에는 batch.state_path [B, 24]가 필요합니다.")
        # 전용 상태 인코더는 원본 배치에서 관측 이력과 전략을 읽는다.
        # 전용 인코더가 없으면 연속값 generator의 인코더가 계산한 이력 표현을 공유한다.
        mem, valid = self._state_memory(batch, c)
        s = None
        if self.cfg.abrupt_cond:
            s = batch.abrupt
            if s.shape != (batch.batch_size,):
                raise ValueError("급변 조건 모델에는 batch.abrupt [B]가 필요합니다.")
            # 이전 구간의 통계와 이력으로 정규분포의 평균과 표준편차를 구한다.
            # 관측 급변 점수의 log-likelihood를 계산하고, 유한한 점수만 합산에 포함한다.
            mu, sd = self.states.abrupt_dist(mem, batch.abrupt_pre)
            known = torch.isfinite(s)
            ll = -0.5 * ((torch.nan_to_num(s) - mu) / sd) ** 2 - torch.log(sd) - 0.5 * _LOG_2PI
            out["abrupt"], out["abrupt_n"] = torch.where(known, ll, torch.zeros_like(ll)), known.long()
        # 관측 상태 경로를 평가한다. 급변 조건을 쓰면 관측 급변 점수 s도 전달한다.
        out["path"], out["path_n"] = self._path_log_prob(mem, valid, path, s)
        if self.treats is not None:
            tp = batch.treat_path
            if tp.shape != (batch.batch_size, N_HOURS):
                raise ValueError("처치 사슬 모델에는 batch.treat_path [B, 24]가 필요합니다.")
            # 마지막 관측 처치(treat0)와 관측 상태 경로를 바탕으로 처치 경로를 평가한다.
            out["treat"], out["treat_n"] = self.treats.log_prob(mem, valid, tp, batch.treat0, path)
            # 질의 시각에 해당하는 처치 정보를 generator 조건 h에 더한다.
            h = self._with_treat(h, c["time"], unk(tp))
        # 같은 방식으로 상태 정보를 더한다. 급변 점수 s는 cfg_drop 적용 시에도 전달한다.
        h = self.path_cond(h, c["time"], unk(path), s)

    # FM 평가에는 고정 시드를 써서 같은 배치에서 보간 시각과 시작 잡음을 재현한다.
    gen = None if self.training else torch.Generator().manual_seed(0)
    out["flow"] = self.flow.loss(y, h, fmask, time=c["time"], var=c["var"], anchor=batch.anchor, generator=gen)
    # 사례별로 generator 점수에 포함된 질의 수를 센다.
    out["flow_n"] = fmask.sum(-1)
    return out
```

### C.1.2 Generative order: state → treatment → 연속 임상 변수

【주 C.1.2】 보고서 3장과 부록 B.4에서 treatment 지정 생성이 실패한 원인이 이 순서에 있다. 24시간 state 경로를 먼저 뽑고, 그 경로를 조건으로 treatment 경로를 뽑은 뒤, 마지막으로 같은 시각의 treatment를 조건으로 연속 임상 변수를 생성한다. 그래서 treatment를 지정해도 state 경로는 바뀌지 않고, 연속 임상 변수는 그 treatment를 받은 환자 집단으로 conditioning될 뿐이다(intervention이 아니다).

파일: `ventflow/models/model.py`

```python
def _sample_with_states(self, batch, c, z, h, mask, n, generator, first_allowed=None, h_null=None, physiology_guidance=None) -> torch.Tensor:
    """한 환자의 상태·처치 경로와 연속 임상 변수가 서로 맞물린 미래 표본을 만든다.

    상태 경로를 먼저 뽑고, 처치 모델이 있으면 그 상태 경로를 보고 처치 경로를 뽑는다.
    Generator가 두 경로를 조건으로 연속값을 뽑으면, 상태와 사망 값까지 합쳐 정렬된 질의 순서로 반환한다 [n·B, Q].
    """
    # 급변 조건을 켠 모델은 급변 점수를 먼저 정해 이후 상태와 연속값 생성에 같은 점수를 쓴다.
    s = self.draw_abrupt(batch, n, generator, cond=c) if self.cfg.abrupt_cond else None
    # 예측 1시간 뒤부터 상태를 이어 뽑는다. 발관·유지에 맞는 첫 상태를 지정했다면 첫 시간에 적용한다.
    # 공통 경로 비교(실험 2)에서는 다른 모델이 뽑은 상태·처치 경로를 그대로 받아 연속값만 생성한다(C.4.2).
    if self.fixed_paths is not None:
        path, fixed_tpath = self.fixed_paths
    else:
        path, fixed_tpath = self.sample_paths(batch, n, generator, cond=c, s=s, first_allowed=first_allowed), None

    # 환자마다 n개 표본을 뽑으므로 각 표본에 같은 질의 시각과 변수 목록을 붙인다.
    time, var = self._expand(c["time"], n), self._expand(c["var"], n)
    # 호흡 보조 상태와 사망은 상태 경로에서 채우므로 generator에는 연속값 질의만 맡긴다.
    fmask = self.flow_mask(var, mask)
    B = batch.batch_size
    # 생성한 상태 경로를 나중에 표본별·환자별로 확인할 수 있도록 저장한다.
    self.last_path = path.reshape(n, B, N_HOURS)
    if self.treats is not None:
        # 이미 뽑은 상태에 맞춰 처치를 생성하고, 각 연속값 질의에는 해당 시각의 처치를 알려준다.
        tpath = fixed_tpath if fixed_tpath is not None else self.sample_treats(batch, path, n, generator, cond=c)
        self.last_treat = tpath.reshape(n, B, N_HOURS)
        h = self._with_treat(h, time, tpath)
        if h_null is not None:
            # CFG의 비교용 조건에는 학습 때처럼 처치를 모른다는 표시를 넣는다.
            h_null = self._with_treat(h_null, time, torch.full_like(tpath, -1))

    # CFG의 비교용 조건은 전략과 처치에 이어 상태 경로도 가린다. 급변 점수를 쓰면 양쪽에 같은 점수를 전달한다.
    if h_null is not None:
        h_null = self.path_cond(h_null, time, torch.full_like(path, -1), s)
    # 실제로 뽑은 상태 경로를 조건에 반영한 뒤, 표본마다 시작 잡음 z에서 연속값을 생성한다.
    hc = self.path_cond(h, time, path, s)
    # 실험 2의 classifier guidance는 분류기 gradient를 velocity에 더하는 보정 함수로 들어온다(C.4.3).
    kw = {"guidance": physiology_guidance} if physiology_guidance is not None else {}
    y = self.flow.decode(z, hc, fmask, time=time, var=var, anchor=self._expand(batch.anchor, n),
                         h_null=h_null, w=self.cfg_w, **kw)
    # NF의 CFG는 이후 재표집에 쓸 log density ratio를 저장한다. FM은 decode에서 두 velocity를 결합한다.
    if h_null is not None:
        r = self.flow.guidance_log_ratio(y, hc, h_null, fmask)
        self.last_log_ratio = None if r is None else r.reshape(n, B)

    # 각 질의 시각에 해당하는 시간별 상태를 찾아 사망 여부와 호흡 보조 상태를 따로 꺼낸다.
    idx = hour_index(time)
    dead = (path.gather(1, idx) == DEAD).to(y.dtype)
    # 호흡 보조 출력에는 사망 범주 대신 마지막 생존 상태를 사용하고, 사망은 별도 질의에 기록한다.
    ss = carry_alive(path).gather(1, idx).to(y.dtype)
    # 연속값과 같은 결과에 담을 수 있도록 호흡 보조 상태를 정규화하고, 상태·사망 질의 자리에 각 값을 넣는다.
    y = torch.where(var == self.cfg.ss_var, (ss - self.cfg.ss_center) / self.cfg.ss_scale, y)
    return torch.where(var == self.cfg.death_var, dead, y)
```

## C.2 Conditional normalizing flow(ProFITi, NF)

【주 C.2】 보고서 부록 A.3. 목표 1·2의 비교 기준인 NF의 구성 요소다. profiti-block은 EL → SITA → Shiesh 순서이고(C.2.4), 전체 변환의 log-determinant가 식 3의 exact density를 준다(C.2.5).

### C.2.1 Element-wise conditional affine(EL)

【주 C.2.1】 Query마다 조건 embedding h로부터 scale과 shift를 만들어 값을 변환한다. Log scale을 tanh로 ±3 안에 묶어 inverse가 수치적으로 안정되게 했다.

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

### C.2.2 SITA와 row diagonal dominance

【주 C.2.2】 Lower-triangular 행렬이므로 determinant는 대각 원소의 곱이고, inverse는 전진 대입으로 구한다. 각 행의 off-diagonal 절댓값 합을 대각 원소의 ρ = 0.9배 미만으로 묶어(row diagonal dominance), 학습 때보다 긴 grid query 목록을 생성할 때도 inverse가 발산하지 않게 했다(부록 A.3 표).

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
      sita_norm이 없는 예전 체크포인트를 읽을 때만 쓴다(config.ModelConfig).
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

### C.2.3 Shiesh activation

【주 C.2.3】 ODE ∂v/∂τ = tanh(b·v)의 해로 만든, invertible하고 실수 전체를 덮는 activation이다. Inverse와 log 미분이 닫힌 형태여서(같은 파일의 _shiesh_core, _shiesh_log_derivative) exact log-likelihood 계산에 그대로 들어간다.

파일: `ventflow/models/nf.py`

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

### C.2.4 Conditional triangular flow(profiti-block을 쌓은 f⁻¹)

【주 C.2.4】 EL → SITA → Shiesh block을 쌓고 끝에 EL을 하나 더 둔다. forward는 데이터 y를 잠재 변수 z로 보내며 z와 log-determinant를 돌려주고, inverse는 z에서 y를 만드는 생성 방향이다.

파일: `ventflow/models/nf.py`

```python
class ConditionalTriangularFlow(nn.Module):
    """[상목] profiti-block은 [1] ConditionalAffine → [2] SITA → [3] Shiesh를 n_flow_blocks개 쌓고, 마지막에 ConditionalAffine을 하나 더 둔 conditional triangular flow이다.
    - forward는 각 층의 log|det|를 더해 change-of-variables 공식(논문 식 3)에 쓸 전체 log|det ∂z/∂y|를 만든다.
    - inverse는 층을 거꾸로 따라가며 각 층의 inverse를 적용한다.
    논문 식 15의 블록은 Shiesh(EL(SITA(y)))로 SITA가 먼저지만, 이 구현은 affine을 SITA 앞에 둔다. 블록을 쌓으면
    affine → SITA → Shiesh → affine → … 로 세 층이 번갈아 놓이는 점은 같다."""
    def __init__(self, cfg: ModelConfig):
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

### C.2.5 Exact density(식 3)

【주 C.2.5】 보고서 부록 A.3.2 식 3의 change-of-variables 공식이다.

파일: `ventflow/models/nf.py`

```python
def log_density(self, y: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor) -> torch.Tensor:
    """log p(y | h) = Σ_k log N(z_k; 0, 1) + log|det ∂z/∂y| [N](fmask 밖 제외)."""
    z, logdet = self(y, h, fmask)
    return _masked(-0.5 * (z**2 + _LOG_2PI), fmask).sum(-1) + logdet
```

## C.3 Conditional Flow Matching(FM)

【주 C.3】 보고서 부록 A.4. 코드의 기호와 식 번호는 Lipman et al.(2024, Flow Matching Guide and Code)을 따른다(x_0 = X_0, x_1 = X_1, x_t = X_τ, u = u^θ_τ, h = 조건 embedding). 학습(C.3.1)과 생성(C.3.2)이 FM의 전부이고, 나머지는 이 문제에 맞춘 velocity field 구조(C.3.3)와 원천 분포(C.3.4)다. 처음 쓴 attention velocity field(VelocityField), GP 원천에서 X_0를 뽑는 correlated_noise는 ventflow/models/fm.py에, GP 모수를 잔차 상관으로 맞추는 코드는 ventflow/fit_fm_noise.py에 있다.

### C.3.1 학습: CFM loss

【주 C.3.1】 직선 경로 X_τ = τ·X_1 + (1−τ)·X_0 위에서 목표 속도 X_1 − X_0를 regression으로 배운다(같은 책 식 2.9·4.86). FMGenerator.loss는 마지막 관측값 μ를 빼고(부록 A.4.2) 원천 분포 변환을 넘긴다.

파일: `ventflow/models/fm.py`

```python
# [상목] 학습에 필요한 CFM loss function
def cfm_loss(field: nn.Module, x_1: torch.Tensor, h: torch.Tensor, mask: torch.Tensor,
             generator: torch.Generator | None = None, noise=None) -> torch.Tensor:
    """사례별 Conditional Flow Matching(CFM) 손실의 -1/2배 [N]을 계산한다.

    계산하는 값:  -1/2 · Σ_k ( u^θ_τ(X_τ | h)_k - (X_1,k - X_0,k) )²     (식 2.9·4.86의 기댓값 안의 항. 연속형 질의 k만 합한다)

    어떤 손실인가: 교재 식 2.9(L^{OT,Gauss}_CFM)에 조건 h를 붙인 형태(식 4.86)다.
      - 경로: 직선(조건부 OT) 경로 X_τ = τ·X_1 + (1 - τ)·X_0 (§4.7 식 4.48). 그래서 목표 속도가 상수 X_1 - X_0다(식 4.33).
      - 원천: 가우시안 X_0 ~ p. noise가 없으면 식 2.9의 N(0, I), 있으면(fm_noise = "gp") 상관이 있는 N(0, Σ).
      식 2.9는 τ·X_0·X_1에 대한 기댓값인데, 이를 정확히 적분할 수 없으므로 사례마다 τ와 X_0를 하나씩 무작위로 뽑아
      그 한 점의 값으로 대신한다(Monte Carlo 추정, 식 4.32·Code 4). X_1은 그 사례의 실제 관측값이다. 하나하나는
      흔들리지만 배치·step에 걸쳐 평균하면 기댓값을 따라간다.

    부호: 손실에 -1/2을 곱해 "클수록 좋은" 값으로 돌려준다. NF의 로그밀도와 같은 자리(ForecastModel.log_prob)에 넣기 위해서다.
    mix 구조(MixVelocityField)면 평균 head의 회귀 오차 Σ_k (m(h_k) - X_1,k)² (식 4.62)도 함께 더한 뒤 -1/2을 곱한다.

    인자:
      field     속도장 네트워크 u^θ_τ (VelocityField 또는 MixVelocityField)
      x_1       X_1, 정렬된 질의 값 [N, Q]
      h         질의별 조건 [N, Q, d]
      mask      [N, Q] bool, True = 이 손실에 넣는 연속 질의(padding·상태 질의는 False)
      generator τ·ε를 뽑을 난수 생성기. 검증 때 고정 seed를 넘겨 매 epoch 같은 τ·X_0로 잰다
      noise     독립 표준 정규 ε [N, Q] → X_0 ~ p로 바꾸는 함수. None이면 X_0 = ε, 즉 p = N(0, I)
    """
    N = x_1.shape[0]
    # [상목] 1. τ ~ U[0, 1]을 사례마다 하나씩 뽑는다.
    tau = torch.rand(N, generator=generator).to(x_1.device, x_1.dtype) # τ ~ U[0, 1] (식 2.9)
    # [상목] 2. 독립 표준 정규 분포 ε ~ N(0, I) [N, Q]를 사례마다 하나씩 뽑는다.
    x_0 = torch.randn(x_1.shape, generator=generator).to(x_1.device, x_1.dtype) # ε ~ N(0, I) (식 2.9의 X_0)
    if noise is not None: x_0 = noise(x_0)  # X_0 ~ N(0, Σ): Σ는 질의 시각·변수로만 정해진다(X_1과 독립, 식 4.3의 독립 결합)
    # [상목] 3. X_τ = τ·X_1 + (1 - τ)·X_0(식 2.3, §4.7 식 4.48)를 계산한다.
    x_1 = torch.where(mask, x_1, torch.zeros_like(x_1)) # padding 질의는 0으로 두어 항등 변환이 되게 한다
    x_t = (1 - tau[:, None]) * x_0 + tau[:, None] * x_1 # X_τ = τ·X_1 + (1 - τ)·X_0 (식 2.3)
    # [상목] 4. u^θ_τ(X_τ | h) = field(X_τ, τ, h, mask)를 계산한다.
    u = field(torch.where(mask, x_t, torch.zeros_like(x_t)), tau, h, mask) # 신경망이 예측한 속도 u^θ_τ(X_τ | h) (식 4.86): 속도장 클래스의 forward를 호출 (x_t의 padding 질의는 0으로 두어 항등 변환이 되게 한다)
    # [상목] 5. 목표 속도 X_1 - X_0(식 2.9, §4.7 식 4.33)를 계산한다.
    dx_t = x_1 - x_0  # ψ̇_τ(X_0 | X_1) = X_1 - X_0 (식 2.6을 식 2.7에 대입 후 X_τ = τ·X_1 + (1 - τ)·X_0를 정리하면 나온다)
    # [상목] 6. 질의별 제곱 오차 (u^θ_τ(X_τ | h)_k - (X_1,k - X_0,k))² (식 2.9)
    sq_err = torch.where(mask, (u - dx_t) ** 2, torch.zeros_like(u))  # [N, Q]
    # [상목] 7. 사례별 합 = L_CFM(θ) = E_{τ, X_0, X_1} ‖u^θ_τ(X_τ | h) - (X_1 - X_0)‖² (식 2.9·4.86)의 사례별
    #    Monte Carlo 표본. 배치 평균이 L_CFM의 추정이다(연속 질의 성분만 합한다).
    cfm_sample = sq_err.sum(-1)  # [N]
    # [상목] 8. mix 구조(MixVelocityField)면 평균 head의 회귀 오차 Σ_k (m(h_k) - X_1,k)² (식 4.62)를 더한다.
    #    L_CFM에는 없는 항이다.
    objective = cfm_sample
    if hasattr(field, "aux_loss"):
        mean_sq_err = field.aux_loss(x_1, h, mask)  # [N]
        objective = objective + mean_sq_err
    # [상목] 9. NF 로그밀도 자리(ForecastModel.log_prob)에 넣으려고 -1/2을 곱해 "클수록 좋은" 값으로 돌려준다.
    return -0.5 * objective
```

```python
def loss(self, y: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, time: torch.Tensor | None = None,
         var: torch.Tensor | None = None, anchor: torch.Tensor | None = None,
         generator: torch.Generator | None = None) -> torch.Tensor:
    """사례별 -1/2·CFM 손실 [N] (식 2.9). 
    X_1 - μ 공간에서 배운다. generator를 주면 τ·X_0를 그것으로 뽑는다(검증 손실 고정)."""
    mu = self.prior_mean(anchor, var)
    return cfm_loss(self.field, y if mu is None else y - mu, h, fmask, generator,
                    lambda eps: self.base_noise(eps, time, var, fmask))
```

### C.3.2 생성: flow ODE 적분과 classifier-free guidance

【주 C.3.2】 Flow ODE(식 3.19)를 midpoint method로 적분한다(§3.4.2). 조건을 모두 가린 embedding h_null을 주면 classifier-free guidance로 (1 − w)·u^θ(·|∅) + w·u^θ(·|c)를 쓴다(식 4.93). FMGenerator.decode는 원천 X_0를 뽑아 적분한 뒤 μ를 더한다.

파일: `ventflow/models/fm.py`

```python
# [상목] Flow ODE를 학습한 u^θ_τ로 적분해 X_1을 산출하는 함수. 
@torch.no_grad()
def integrate(field: nn.Module, x_0: torch.Tensor, h: torch.Tensor, mask: torch.Tensor, steps: int = 16,
              h_null: torch.Tensor | None = None, w: float = 1.0) -> torch.Tensor:
    """ [상목] Flow ODE d/dτ ψ_τ = u^θ_τ(ψ_τ | h)(식 3.19)를 ψ_0 = X_0(= x_0)에서 τ = 0 → 1로 적분해 X_1을 산출한다.
    여기서는 [REF 3] 교재 12p.에 짧게 소개된 the second-order midpoint method(§3.4.2, Code 1의 step·Code 2)로 적분한다.
    X_{τ+Δ} = X_τ + Δ·u^θ_{τ+Δ/2}(X_τ + (Δ/2)·u^θ_τ(X_τ)), Δ = step_size = 1/steps.
    h_null을 주면 classifier-free guidance: ũ = (1 - w)·u^θ(· | ∅) + w·u^θ(· | c)(식 4.93)."""

    # [상목] u^θ_τ(X_τ) 가 식에 두번 들어가므로 중간에 계산해 재사용한다. 
    def velocity(x_t, tau):
        tau_n = torch.full((x_t.shape[0],), tau, device=x_t.device, dtype=x_t.dtype)  # 사례마다 같은 τ [N]
        u = field(x_t, tau_n, h, mask)  # u^θ_τ(x | H, c) (식 4.93)
        if h_null is not None and w != 1.0:
            u_null = field(x_t, tau_n, h_null, mask)  # u^θ_τ(x | H, ∅) (식 4.93)
            u = u_null + w * (u - u_null)  # = (1 - w)·u_null + w·u (식 4.93)
        return u

    x_t = torch.where(mask, x_0, torch.zeros_like(x_0))  # τ = 0에서 X_τ = X_0
    step_size = 1.0 / steps  # Δ (Code 2의 step_size)
    for k in range(steps):
        tau = k * step_size
        # X_τ + (Δ/2)·u^θ_τ(X_τ) (midpoint method, 교재 §3.4.2 Code 1의 step)
        x_mid = x_t + 0.5 * step_size * velocity(x_t, tau) 
        # X_{τ+Δ} = X_τ + Δ·u^θ_{τ+Δ/2}(x_mid) (midpoint method, 교재 §3.4.2 Code 1의 step)
        x_t = x_t + step_size * velocity(x_mid, tau + 0.5 * step_size)  
    return torch.where(mask, x_t, torch.zeros_like(x_t))  # τ = 1에서 X_τ = X_1
```

```python
def decode(self, z: torch.Tensor, h: torch.Tensor, fmask: torch.Tensor, *, time: torch.Tensor | None = None,
           var: torch.Tensor | None = None, anchor: torch.Tensor | None = None,
           h_null: torch.Tensor | None = None, w: float = 1.0) -> torch.Tensor:
    """독립 표준 정규 ε(인자 z) [N, Q] → 원천 X_0 ~ p → flow ODE 적분(X_1 - μ 공간, 식 3.19) → μ를 더한
    X_1 [N, Q]."""
    x_0 = self.base_noise(z, time, var, fmask)  # X_0 ~ p
    x_1 = integrate(self.field, x_0, h, fmask, self.steps, h_null, w)  # X_1 - μ 공간의 표본
    mu = self.prior_mean(anchor, var)
    return x_1 if mu is None else x_1 + torch.where(fmask, mu, torch.zeros_like(mu))
```

### C.3.3 Query별 중심과 잔차 mixing

【주 C.3.3】 분포의 중심은 query 자신의 값과 조건만 보는 pointwise 네트워크 g가 정하고, query 사이의 상관은 평균 head m으로 중심을 뺀 잔차 X_τ,j − τ·m(h_j)에 거는 유계 선형 mixing이 맡는다. 측정 패턴은 mixing 계수에만 들어가고 평균이 0인 잔차에 곱해지므로 분포의 중심을 옮기지 못한다(부록 A.4.1).

파일: `ventflow/models/fm.py`

```python
# [변경 이유] attn 구조의 쏠림을 막으려고 v12에서 바꿨다. 값의 중심은 다른 질의를 보지 않는 g가 정하게 하고, 측정 패턴은
#   평균이 0인 잔차에 곱해지는 α에만 들어가게 해서, 측정 패턴이 상관에는 쓰이되 중심을 옮기지는 못하게 했다.
class MixVelocityField(nn.Module):
    """u^θ_τ(X_τ | h)_k = g(X_τ,k, τ, h_k) + c(h_k, τ) · Σ_{j≠k} α_kj(h, τ) · (X_τ,j - τ·m(h_j)).

    - g: pointwise 잔차 MLP(fm_layers개 블록). 자기 질의만 보므로 측정 패턴을 보지 않는다. 분포의 중심을 정한다.
    - m: 평균 head. h_j만 보고 m(h_j) ≈ E[X_1,j | h_j]를 회귀로 배운다(aux_loss, 명제 1 식 4.25–4.26). τ·m(h_j)는
      E[X_τ,j | h]의 추정이다(E[X_0] = 0). mixing 안에서는 gradient를 끊는다.
    - α: SITA처럼 tanh 점수를 행마다 1 + Σ|점수|로 나눠 Σ_j |α_kj| < 1로 묶은 mixing 계수. 다른 질의의 존재는
      여기에만 들어간다. 정규분포 목표의 주변 속도 u_τ(x) = (E[X_1 | X_τ = x] - x)/(1 - τ)(식 4.56)는 x에 대해
      아핀이므로, 선형 mixing으로 상관을 표현할 수 있다.
    - c: 질의별 mixing 세기(h_k, τ의 선형 head).
    출력 head(g의 마지막 층과 c)는 0으로 초기화해 학습 시작 때 속도가 0이다(생성이 항등).
    """

    def __init__(self, cfg: ModelConfig):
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
        """m(h_k) ≈ E[X_1,k | h_k](식 4.26): 질의별 조건부 평균 [N, Q]. h_k만 본다."""
        return self.mean(h).squeeze(-1)

    def aux_loss(self, x_1: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """평균 head의 사례별 제곱 오차 합 Σ_k (m(h_k) - X_1,k)² [N](연속 질의만). 조건부 매칭 손실(식 4.62)에서
        f = X_1로 둔 것이고, 최소점이 E[X_1 | h]다(정리 7 식 4.64). x_1 = X_1 [N, Q]."""
        err = (self.mean_of(h) - x_1) ** 2
        return torch.where(mask, err, torch.zeros_like(err)).sum(-1)

    def forward(self, x_t: torch.Tensor, tau: torch.Tensor, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x_t = X_τ [N, Q], tau = τ [N], h [N, Q, d], mask [N, Q](True = 연속 질의) → u^θ_τ [N, Q](mask 밖은 0)."""
        te = self.tau(tau).unsqueeze(1)  # [N, 1, d]
        hid = h + self.y_in(x_t.unsqueeze(-1)) + te
        for blk in self.blocks:
            hid = hid + blk(hid)
        g = self.out(hid).squeeze(-1)  # pointwise: 자기 질의만 본다
        hc = h + te
        w = torch.tanh(self.q(hc) @ self.k(hc).transpose(1, 2) * self.scale)  # [N, Q, Q]
        Q = h.shape[1]
        off_diag = ~torch.eye(Q, dtype=torch.bool, device=h.device)
        pair = mask[:, :, None] & mask[:, None, :] & off_diag
        w = torch.where(pair, w, torch.zeros_like(w))
        alpha = w / (1.0 + w.abs().sum(-1, keepdim=True))  # Σ_j |α_kj| < 1
        r = x_t - tau[:, None] * self.mean_of(h).detach()  # 잔차 r_j = X_τ,j - τ·m(h_j) ≈ X_τ,j - E[X_τ,j | h]
        r = torch.where(mask, r, torch.zeros_like(r))
        mix = (alpha @ r.unsqueeze(-1)).squeeze(-1)
        u = g + self.mix_gain(hc).squeeze(-1) * mix
        return torch.where(mask, u, torch.zeros_like(u))
```

### C.3.4 Gaussian process 원천 분포

【주 C.3.4】 변수마다 시간 커널 K_w = ρ_w + (1 − ρ_w)·exp(−|Δt|/ℓ_w)의 독립 GP를 같은 시각 변수 간 상관 행렬 R의 대칭 제곱근 M = R^(1/2)로 섞은 공분산 Σ = Σ_w M[v_k, w]·M[v_j, w]·K_w(Δt)(linear model of coregionalization)를 만든다(부록 A.4.3). 원천 X_0 ~ N(0, Σ)는 이 Σ의 Cholesky 인수로 뽑는다. 공분산은 query의 시각·변수로만 정해져 X_1과 독립이다.

파일: `ventflow/models/fm.py`

```python
# 교재처럼 질의마다 독립인 잡음 N(0, I)를 쓰면 "1시간 전 값과 지금 값이 비슷하다" 같은 시간 상관을 속도장이 처음부터 만들어야 하는데, mix 구조로는 모자라 생성 경로가 실제보다 들쭉날쭉했다(v13).
# 그래서 v15에서 잡음 자체에 같은 변수의 시간 상관을 넣었다(N(0, Σ)).
# Nugget η도 시험했으나(v16) 생성 경로의 상관이 오히려 약해져 최종에서는 쓰지 않는다.
def gp_covariance(time: torch.Tensor, var: torch.Tensor, mask: torch.Tensor, rho: torch.Tensor,
                  ell: torch.Tensor, nugget: torch.Tensor | None = None, jitter: float = GP_JITTER,
                  mix: torch.Tensor | None = None) -> torch.Tensor:
    """상관 원천 분포 p = N(0, Σ)의 공분산 Σ [N, Q, Q](fm_noise = "gp", 모듈 설명 참고).

    time [N, Q](h), var [N, Q](변수 번호), mask [N, Q](True = flow 질의), rho·ell [V](변수별 공통 성분 비율, AR(1)
    시간 척도 h), nugget [V](η_v, None이면 0). 같은 변수의 서로 다른 flow 질의끼리
    K = (1 - η_v)·[ρ_v + (1 - ρ_v)·exp(-|Δt|/ℓ_v)], 대각 1, 그 밖의 짝은 0, mask 밖 질의는 단위 행렬 행이다.
    반환 Σ = (1 - δ)·K + δ·I(대각 1). K는 (1 - η)·(상수 커널 + 지수 커널) + η·I라 양의 준정부호다.
    mix [V, V](M = R^(1/2), 행 노름 1)를 주면 flow 질의의 모든 짝에 대해 K = Σ_w M[v_k, w]·M[v_j, w]·K_w(Δt)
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
        # [변경 이유] 다른 변수끼리의 상관(예: pH와 PaCO₂)도 잡음에 넣는 분기(v18). 아래 coregionalization_mix 참고.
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
# 같은 변수의 시간 상관만 넣었더니(v15) 함께 움직여야 할 변수들이 따로 놀았다(예: pH가 내려갈 때 PaCO₂가 오르지 않음). 
# 그래서 변수 간 상관을 더했다. 두 상관을 단순히 가중합하면 서로를 덮어 버려서, 변수마다 자기 시간 상관을 가진 잡음을 만든 뒤 R^(1/2)로 섞는 방식(LMC)을 택했다. 
# 이렇게 하면 두 상관이 각각 유지된다.
def coregionalization_mix(R: torch.Tensor) -> torch.Tensor:
    """변수 간 상관 행렬 R(대각 1, 대칭 양의 준정부호) → 대칭 제곱근 M = R^(1/2). M Mᵀ = R이라 M의 행 norm은 1이다."""
    lam, U = torch.linalg.eigh(R.double())
    return (U @ torch.diag(lam.clamp_min(0).sqrt()) @ U.T).to(R.dtype)
```

## C.4 결정 conditioning과 g-computation

【주 C.4】 보고서 2장, 부록 A.5–A.7, B.2–B.4. 결정이 첫 state로 정의되므로 state 경로에 거는 classifier guidance는 첫 state 제약(C.4.1)과 같아져 direct conditioning과 같은 분포를 겨냥한다. 그래서 실험 2는 direct conditioning 모델이 첫 state를 제약해 뽑은 같은 state·treatment 경로 위에서(C.4.2), 결정 없이 학습한 모델에 생리 분류기의 gradient를 더해(C.4.3) direct conditioning과 비교한다. Treatment model의 지정(ventflow/models/states.py의 TreatDecoder.sample)과 시나리오 요약(ventflow/review/scenarios.py의 summarize)도 같은 파일에 있다.

### C.4.1 첫 state 제약

【주 C.4.1】 first_allowed로 첫 시각 state 분포를 결정 a와 양립하는 state 집합 S_a로 잘라 다시 정규화한 뒤, 이후 시각은 autoregressive하게 이어 뽑는다. 그 결과 p(Y | H, S₁ ∈ S_a)에서 버리는 표본 없이 정확히 뽑는다.

파일: `ventflow/models/states.py`

```python
@torch.no_grad()
def sample(self, memory, memory_valid, u: torch.Tensor, s: torch.Tensor | None = None,
           first_allowed: torch.Tensor | None = None) -> torch.Tensor:
    """앞서 뽑은 상태를 다음 시간의 입력으로 넘겨 24시간 상태 경로를 생성한다.

    발관·유지 시나리오에 맞는 경로를 바로 뽑도록 first_allowed [B, 6]으로 첫 1시간의 허용 상태를 지정할 수 있다.
    """
    B, n, _ = u.shape
    prev = torch.full((B, n, N_HOURS), UNKNOWN, dtype=torch.long, device=u.device)
    prev[..., 0] = START
    path = torch.empty((B, n, N_HOURS), dtype=torch.long, device=u.device)
    for h in range(N_HOURS):
        p = torch.softmax(self.logits(memory, memory_valid, prev[..., : h + 1], s)[..., h, :], dim=-1)
        # 첫 시간에는 시나리오에 맞는 상태만 남기고, 남은 확률의 합을 1로 맞춘다.
        if h == 0 and first_allowed is not None:
            p = p * first_allowed.unsqueeze(1).to(p.dtype)
            p = p / p.sum(-1, keepdim=True).clamp(min=1e-12)
        st = (torch.cumsum(p, -1) < u[..., h : h + 1]).sum(-1).clamp(max=N_STATES - 1)
        path[..., h] = st
        if h + 1 < N_HOURS:
            prev[..., h + 1] = st
    return path
```

### C.4.2 공통 state·treatment 경로

【주 C.4.2】 보고서 2장 실험 2와 부록 B.2. 경로는 direct conditioning 모델(path_model)이 첫 state를 결정에 맞게 제한해 뽑고(C.4.1), 비교할 모델은 그 경로를 그대로 받아 연속 임상 변수만 생성한다. 경로와 연속값의 시작 noise를 서로 다른 난수 생성기에서 같은 seed로 뽑아, 두 방법이 사례마다 같은 경로와 같은 noise를 쓴다(짝지은 비교). 그래서 reintubation과 death는 두 방법에서 같다.

파일: `ventflow/guidance/sampler.py`

```python
@torch.no_grad()
def sample(self, examples: list[CaseExample], strategies, seed: int) -> tuple[list[np.ndarray], list[dict]]:
    path_gen = torch.Generator().manual_seed(seed)
    flow_gen = torch.Generator().manual_seed(seed + 1_000_003)
    outs, diags = [], []
    n = self.n_out
    for s in range(0, len(examples), self.batch_size):
        chunk = examples[s : s + self.batch_size]
        expanded, indices = zip(*(ensure_queries(ex, self.grid) for ex in chunk))
        batch = collate_examples(expanded, max_queries=None, max_history=self.max_history, pad_multiple=64).to(self.device)
        a = [int(x) for x in strategies[s : s + len(chunk)]]
        allowed = torch.zeros(len(chunk), 6, dtype=torch.bool, device=self.device)
        for b, ab in enumerate(a):
            allowed[b, list(FIRST_ALLOWED[ab])] = True
        c = self.path_model.condition(batch)
        path = self.path_model.sample_paths(batch, n, path_gen, cond=c, first_allowed=allowed)
        tpath = (self.path_model.sample_treats(batch, path, n, path_gen, cond=c)
                 if self.path_model.treats is not None else None)
        guidance = None
        if self.classifier is not None and self.strength:
            from .physiology import make_guidance

            original_indices = torch.as_tensor(np.stack(indices), device=self.device)
            sorted_indices = self.model._sort_order(batch).argsort(dim=1).gather(1, original_indices)
            guidance = make_guidance(self.classifier, sorted_indices,
                                     torch.tensor(a, device=self.device), self.strength)
        self.model.fixed_paths = (path, tpath)
        try:
            smp = self.model.sample(batch, n, generator=flow_gen, physiology_guidance=guidance).cpu().numpy()
        finally:
            self.model.fixed_paths = None
        for b, ex in enumerate(chunk):
            outs.append(smp[:, b, : len(ex.query_time)])
            diags.append({"strategy": a[b], "discard_frac": 0.0, "failed": False})
    return outs, diags
```

### C.4.3 Classifier guidance: 분류기 gradient

【주 C.4.3】 보고서 부록 A.5. 분류기 p_φ(a | H, X_τ)는 FM 경로 위 중간 시점 τ의 HR·MAP·RR·SpO₂ grid 값과 τ를 받아 결정을 예측한다. 생성의 매 단계에서 ∇ log p_φ(a | ·)를 velocity로 바꿔 더한다. logit에 τ를 곱해 두어, 선형 Gaussian 경로에서 score를 velocity로 바꿀 때의 1/τ가 상쇄된다. GP 원천 분포를 쓰면 gradient를 같은 공분산으로 다른 query에도 퍼뜨린다.

파일: `ventflow/guidance/physiology.py`

```python
def velocity_score(self, x, center, tau, target):
    # The factor tau in the logit cancels the 1/tau in the linear Gaussian
    # path's score-to-velocity conversion, including the limit at tau=0.
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        baseline, evidence = self.parts(x, center, tau)
        residual = target - (baseline + tau * evidence).detach().sigmoid()
        return torch.autograd.grad(evidence, x, residual)[0]


def correction(x, tau):  # make_guidance가 만드는 velocity 보정
    grid = x.gather(1, indices) + center
    score = classifier.velocity_score(grid, center, tau, target)
    if cross_covariance is None:
        direction = torch.zeros_like(x).scatter(1, indices, score)
    else:
        direction = torch.einsum("bqk,nbk->nbq", cross_covariance,
                                 score.reshape(n, case_count, grid_size)).reshape_as(x)
    return strength * (1 - tau[:, None]) * direction * mask
```

### C.4.4 Treatment를 지정한 생성(시나리오)

【주 C.4.4】 같은 seed로 treatment만 바꿔 생성해 시나리오끼리 state 경로와 base noise를 공유하게 한다(common random numbers). 사례별 '중단 − 유지' 차이는 이 표본들로 계산한다(부록 B.4.1).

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
