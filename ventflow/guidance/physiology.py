"""Time-dependent classifier guidance for the continuous physiology FM."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ventflow.config import seed_everything, select_device
from ventflow.config.settings import PROJECT_ROOT
from ventflow.models.fm import gp_covariance

from .grid import CLASSIFIER_VARS, GRID_HOURS, observed_grid


class PhysiologyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        width = len(CLASSIFIER_VARS) * len(GRID_HOURS)
        self.baseline = nn.Linear(width, 1)
        self.evidence = nn.Sequential(nn.Linear(2 * width + 1, 128), nn.GELU(), nn.Linear(128, 1))

    def parts(self, x, center, tau):
        baseline = self.baseline(center).squeeze(-1)
        evidence = self.evidence(torch.cat((x, center, tau[:, None]), dim=-1)).squeeze(-1)
        return baseline, evidence

    def forward(self, x, center, tau):
        baseline, evidence = self.parts(x, center, tau)
        return baseline + tau * evidence

    def velocity_score(self, x, center, tau, target):
        # The factor tau in the logit cancels the 1/tau in the linear Gaussian
        # path's score-to-velocity conversion, including the limit at tau=0.
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            baseline, evidence = self.parts(x, center, tau)
            residual = target - (baseline + tau * evidence).detach().sigmoid()
            return torch.autograd.grad(evidence, x, residual)[0]


def flow_signature(model, fs):
    cfg = model.cfg
    keys = ("fm_prior", "fm_noise", "fm_noise_rho", "fm_noise_ell", "fm_noise_nugget", "fm_noise_cross")
    return {"flow": {key: getattr(cfg, key, None) for key in keys}, "features": fs.to_dict()}


def make_guidance(classifier, per_case_indices, strategies, strength):
    case_count = len(strategies)

    def prepare(flow, time, var, mask, mu):
        grid_size = per_case_indices.shape[-1]
        n = time.shape[0] // case_count
        indices = per_case_indices.repeat(n, 1)
        center = (torch.zeros_like(time[:, :grid_size]) if mu is None else mu.gather(1, indices))
        target = strategies.repeat(n).to(center.dtype)
        cross_covariance = None
        if flow.noise_kind == "gp":
            covariance = gp_covariance(time[:case_count], var[:case_count], mask[:case_count],
                                       flow.rho, flow.ell, flow.nugget, mix=flow.mix)
            cross_covariance = covariance.gather(
                2, per_case_indices[:, None, :].expand(-1, time.shape[1], -1))

        def correction(x, tau):
            grid = x.gather(1, indices) + center
            score = classifier.velocity_score(grid, center, tau, target)
            if cross_covariance is None:
                direction = torch.zeros_like(x).scatter(1, indices, score)
            else:
                direction = torch.einsum("bqk,nbk->nbq", cross_covariance,
                                         score.reshape(n, case_count, grid_size)).reshape_as(x)
            return strength * (1 - tau[:, None]) * direction * mask

        return correction

    return prepare


def main(argv=None):
    from ventflow.features.dataset import CaseAssembler, FeatureSpace, build_target_obs, sample_cases
    from ventflow.models.training import load_checkpoint
    from ventflow.train import load_inputs

    parser = argparse.ArgumentParser(description="Train the time-dependent physiology classifier")
    parser.add_argument("--base", default="exp2_fm_base")
    parser.add_argument("--run", default="exp2_physiology")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--m1", type=Path, default=PROJECT_ROOT / "data" / "m1")
    parser.add_argument("--m2", type=Path, default=PROJECT_ROOT / "data" / "m2")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.k) < 1:
        parser.error("epochs, batch-size and k must be positive")
    seed_everything(args.seed)
    device = select_device(args.device)
    base, extra = load_checkpoint(PROJECT_ROOT / "outputs" / args.base / "model.pt", device)
    if not base.is_fm or not base.cfg.discrete_states:
        parser.error("the base must be a Flow Matching model with discrete states")
    fs = FeatureSpace.from_dict(extra["feature_space"])
    signature = flow_signature(base, fs)
    cases, hourly, stays, obs, fio2, vent, text = load_inputs(
        args.m1, args.m2, extra.get("limit_patients"), args.seed)
    assembler = CaseAssembler(fs, obs, build_target_obs(obs, fio2, vent, text), hourly, cases, stays)
    codes = [fs.out_codes[name] for name in CLASSIFIER_VARS]
    times = torch.as_tensor(np.repeat(GRID_HOURS, len(codes)), device=device)[None]
    variables = torch.tensor(codes * len(GRID_HOURS), device=device)[None]
    factor = None
    if base.flow.noise_kind == "gp":
        flow = base.flow
        covariance = gp_covariance(times, variables, torch.ones_like(times, dtype=torch.bool),
                                   flow.rho, flow.ell, flow.nugget, mix=flow.mix)
        factor = torch.linalg.cholesky(covariance[0])
        del flow

    use_prior = base.flow.prior != "none"
    del base

    def dataset(split, seed):
        rng = np.random.default_rng(seed)
        positions = sample_cases(cases, split, args.k, rng)
        grids, centers, targets = [], [], []
        for position in positions:
            ex = assembler.example(position, rng)
            grids.append(observed_grid(ex, codes).ravel())
            anchor = ex.anchor[codes]
            center = anchor[:, 0] * anchor[:, 2] if use_prior else np.zeros(len(codes))
            centers.append(np.tile(center, len(GRID_HOURS)))
            targets.append(ex.strategy)
        if set(targets) != {0, 1}:
            parser.error(f"{split} must contain both strategies")
        return tuple(torch.as_tensor(np.asarray(values), device=device, dtype=torch.float32)
                     for values in (grids, centers, targets))

    train = dataset("train", args.seed + 1)
    validation = dataset("val", args.seed + 2)
    classifier = PhysiologyClassifier().to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-3)

    def loss(data, idx, generator):
        y, center, target = (tensor[idx] for tensor in data)
        tau = torch.rand(len(idx), generator=generator).to(device)
        noise = torch.randn(y.shape, generator=generator).to(device)
        if factor is not None:
            noise = noise @ factor.T
        x = center + tau[:, None] * (y - center) + (1 - tau[:, None]) * noise
        return F.binary_cross_entropy_with_logits(classifier(x, center, tau), target)

    generator = torch.Generator().manual_seed(args.seed)
    best = float("inf")
    out = PROJECT_ROOT / "outputs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        for idx in torch.randperm(len(train[0]), generator=generator).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss(train, idx, generator).backward()
            optimizer.step()
        with torch.no_grad():
            fixed = torch.Generator().manual_seed(args.seed + 3)
            val_loss = sum(len(idx) * loss(validation, idx, fixed).item()
                           for idx in torch.arange(len(validation[0])).split(args.batch_size)) / len(validation[0])
        print(f"epoch {epoch + 1}: validation log loss {val_loss:.5f}", flush=True)
        if val_loss < best:
            best = val_loss
            tmp = out / "physiology.pt.tmp"
            torch.save({"state_dict": classifier.state_dict(), "signature": signature,
                        "base_run": args.base, "val_loss": best}, tmp)
            tmp.replace(out / "physiology.pt")
    if best == float("inf"):
        raise RuntimeError("No finite validation loss")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
