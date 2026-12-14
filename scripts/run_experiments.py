"""Prepare and run the re_v21-based comparisons on one machine."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
GP = OUTPUTS / "re_v13" / "fm_noise_cross.json"
EXTRA_INPUTS = ("sedation", "fluids", "nmb", "urine", "body")
LABS = ("platelets", "bilirubin", "glucose")
TRAIN = (
    "--discrete-states", "--derived-inputs", "all", "--history-h", "72",
    "--therapy-chain", "--more-inputs", "labs,therapy,urine,body",
    "--epochs", "60", "--lr-cosine", "--max-history", "1536",
)
DIRECT = ("--strategy", "--cfg-drop", "0.1")
FM = ("--generator", "fm", "--fm-arch", "mix", "--fm-prior", "locf")
EXT_WEIGHT = 15.0  # Extubation is about 6% of training cases; weight 15 brings it near half.
EVAL = ("--grid", "--samples", "100", "--batch-size", "8", "--max-history", "1536")


def has_labs() -> bool:
    from pyarrow import dataset

    lab = DATA / "m2" / "obs_lab.parquet"
    if not lab.is_file():
        return False
    table = dataset.dataset(lab)
    return all(table.count_rows(filter=dataset.field("var") == name) for name in LABS)


def complete_run(name: str, artifact: str = "model.pt") -> bool:
    directory = OUTPUTS / name
    if not (directory / artifact).is_file():
        return False
    if not (directory / "report.json").is_file():
        raise SystemExit(f"Incomplete run: {directory}. Restore its report.json or move the incomplete run aside.")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--through", choices=("prepare", "train", "validation", "test"), default="validation",
                        help="Last stage to run. Pass test after reviewing validation.")
    parser.add_argument("--physiology-guidance", action="store_true",
                        help="Also evaluate the four in-process physiology guidance comparisons on validation.")
    parser.add_argument("--sweep-fm-generation", action="store_true",
                        help="Only compare CFG and integration steps on validation using the existing re_v21 model.")
    parser.add_argument("--compare-history-encoders", action="store_true",
                        help="Compare Transformer and GraFITi-style FM histories with the re_v21 path frozen.")
    parser.add_argument("--history-encoder", choices=("transformer", "grafiti"),
                        help="Run only this encoder with --compare-history-encoders.")
    parser.add_argument("--grafiti-nf-fm", action="store_true",
                        help="Train and evaluate NF and FM with the original GraFITi graph encoder.")
    parser.add_argument("--exp1-layers", type=int, metavar="N",
                        help="Retrain experiment 1 (Transformer FM and NF, GraFITi NF) with N encoder layers. "
                             "Runs get an _lN suffix, train for 40 epochs, and the existing two-layer runs stay untouched.")
    parser.add_argument("--exp2-layers", type=int, metavar="N",
                        help="Retrain experiment 2 (direct FM, decision-free FM bases with and without extubation "
                             "weight) with N encoder layers and evaluate every arm on validation. "
                             "Runs get an _lN suffix; the direct FM is shared with --exp1-layers N.")
    parser.add_argument("--exp2-references", action="store_true",
                        help="Add experiment 2 references on validation: the decision-free FM without conditioning, "
                             "state-constrained conditioning, and an extubation-weighted base for post-hoc methods.")
    parser.add_argument("--exp2-shared-path", action="store_true",
                        help="Experiment 2 main comparison on validation: direct conditioning and classifier guidance "
                             "generate the continuous variables on the same state and treatment paths drawn by re_v21.")
    parser.add_argument("--exp2-path-free", action="store_true",
                        help="Experiment 2 with the decision entering guidance only through the classifier: train a "
                             "decision-free FM whose continuous generator does not see the state and treatment paths "
                             "(chains frozen from exp2_fm_base), then compare it with and without the physiology "
                             "classifier against direct conditioning on validation.")
    parser.add_argument("--guidance-strengths", default="1", metavar="W[,W...]",
                        help="Classifier gradient scales to evaluate with --exp2-shared-path or --exp2-path-free, "
                             "e.g. 1,2,4. Evaluations already on disk are skipped, and the summary gets one row per scale.")
    parser.add_argument("--physiology-classifier", default="exp2_physiology", metavar="RUN",
                        help="Physiology classifier run for --exp2-shared-path and --exp2-path-free guidance (trained "
                             "with the default options when missing only if it is exp2_physiology).")
    parser.add_argument("--resume", action="store_true",
                        help="Continue every interrupted training run from outputs/<run>/checkpoint.pt "
                             "(runs without a checkpoint start from scratch).")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without writing files.")
    args = parser.parse_args(argv)
    device = ("--device", args.device)

    def run(*command: str) -> None:
        if args.resume and command[:2] == ("-m", "ventflow.train"):
            name = command[command.index("--run") + 1]
            if (OUTPUTS / name / "checkpoint.pt").is_file():
                command = (*command, "--resume")
        full = [sys.executable, *command]
        print(shlex.join(full), flush=True)
        if not args.dry_run:
            subprocess.run(full, cwd=ROOT, check=True)

    if sum((args.sweep_fm_generation, args.compare_history_encoders, args.grafiti_nf_fm, args.exp2_references,
            args.exp2_shared_path, args.exp2_path_free,
            args.exp1_layers is not None, args.exp2_layers is not None)) > 1:
        parser.error("Choose a single comparison mode.")
    try:
        strengths = [float(w) for w in args.guidance_strengths.split(",")]
    except ValueError:
        parser.error("--guidance-strengths takes comma-separated numbers, e.g. 1,2,4")
    if any(not math.isfinite(w) or w <= 0 for w in strengths):
        parser.error("--guidance-strengths must be positive")
    if strengths != [1.0] and not (args.exp2_shared_path or args.exp2_path_free):
        parser.error("--guidance-strengths requires --exp2-shared-path or --exp2-path-free")
    if args.physiology_classifier != "exp2_physiology" and not (args.exp2_shared_path or args.exp2_path_free):
        parser.error("--physiology-classifier requires --exp2-shared-path or --exp2-path-free")
    strength_args = ("--strengths", ",".join(f"{w:g}" for w in strengths),
                     *(() if args.physiology_classifier == "exp2_physiology"
                       else ("--classifiers", f"exp2_physiology,{args.physiology_classifier}")))

    def evaluate_guidance(common: tuple[str, ...], run_name: str, classifier: str) -> None:
        """Classifier guidance at every scale, then the same model without the gradient; skip finished evaluations."""
        for w in strengths:
            out = OUTPUTS / run_name / f"heldout_queries_val_sharedpath_re_v21_physiology_{classifier}_w{w:g}_mm50_grid.csv.gz"
            if not out.is_file():
                run(*common, "--run", run_name, "--physiology-classifier", classifier, "--physiology-strength", f"{w:g}")
        if not (OUTPUTS / run_name / "heldout_queries_val_sharedpath_re_v21_mm50_grid.csv.gz").is_file():
            run(*common, "--run", run_name)

    if args.history_encoder and not args.compare_history_encoders:
        parser.error("--history-encoder requires --compare-history-encoders.")
    if args.sweep_fm_generation:
        if not args.dry_run and not complete_run("re_v21"):
            parser.error("--sweep-fm-generation requires the re_v21 checkpoint")
        common = ("-m", "ventflow.evaluate", "--run", "re_v21", "--split", "val",
                  "--max-maintain", "1000", *EVAL, *device)
        for options in ((), ("--fm-steps", "32"), ("--cfg-w", "0.75"), ("--cfg-w", "1.25")):
            run(*common, *options)
        return 0

    if args.compare_history_encoders:
        if not args.dry_run and (not complete_run("re_v21") or not GP.is_file()):
            parser.error("--compare-history-encoders requires re_v21 and its GP noise settings")
        encoders = (args.history_encoder,) if args.history_encoder else ("transformer", "grafiti")
        for encoder in encoders:
            name = f"exp_fm_history_{encoder}"
            if not complete_run(name):
                run("-m", "ventflow.train", "--run", name, *TRAIN, *DIRECT, *FM,
                    "--fm-noise", "gp", "--fm-noise-params", str(GP), "--freeze-path-from", "re_v21",
                    "--history-encoder", encoder, *device)
            if args.through != "train":
                run("-m", "ventflow.evaluate", "--run", name, "--split", "val", *EVAL, *device)
        return 0

    if args.exp2_shared_path:
        if not args.dry_run and not (complete_run("re_v21") and complete_run("exp2_fm_base")):
            parser.error("--exp2-shared-path requires re_v21 and exp2_fm_base")
        classifier = args.physiology_classifier  # depends only on the GP noise and features
        if classifier == "exp2_physiology" and not (OUTPUTS / classifier / "physiology.pt").is_file():
            run("-m", "ventflow.guidance.physiology", "--base", "exp2_fm_base", "--run", classifier, *device)
        elif not args.dry_run and not (OUTPUTS / classifier / "physiology.pt").is_file():
            parser.error(f"outputs/{classifier}/physiology.pt is missing: train it with ventflow.guidance.physiology")
        # Only extubations are scored, so keep 50 maintain cases (summarize_exp2.MAINTAIN).
        common = ("-m", "ventflow.evaluate", "--split", "val", "--shared-path-from", "re_v21",
                  "--max-maintain", "50", *EVAL, *device)
        run(*common, "--run", "re_v21")  # direct conditioning on its own paths
        evaluate_guidance(common, "exp2_fm_base", classifier)  # classifier guidance, and the FM without the gradient
        if not (OUTPUTS / "baseline_locf_extubation_val.csv.gz").is_file():
            run("scripts/extubation_locf.py", "--split", "val")
        run("scripts/summarize_exp2.py", "--split", "val", *strength_args)
        return 0

    if args.exp2_path_free:
        # The shared paths fix the first state to the decision, so a generator conditioned on them already knows the
        # decision. This base sees no future path, and the decision reaches its continuous variables only through
        # the classifier gradient. Reintubation and death still come from the shared re_v21 paths for every arm.
        if not args.dry_run and not (complete_run("re_v21") and complete_run("exp2_fm_base") and GP.is_file()):
            parser.error("--exp2-path-free requires re_v21, exp2_fm_base and the GP noise settings")
        base = "exp2_fm_pathfree"
        if not complete_run(base):
            run("-m", "ventflow.train", "--run", base, *TRAIN, *FM, "--fm-noise", "gp", "--fm-noise-params", str(GP),
                "--flow-path-free",
                "--freeze-path-from", "exp2_fm_base", "--history-encoder", "transformer", *device)
        if args.through == "train":
            return 0
        classifier = args.physiology_classifier  # depends only on the GP noise and features
        if classifier == "exp2_physiology" and not (OUTPUTS / classifier / "physiology.pt").is_file():
            run("-m", "ventflow.guidance.physiology", "--base", "exp2_fm_base", "--run", classifier, *device)
        elif not args.dry_run and not (OUTPUTS / classifier / "physiology.pt").is_file():
            parser.error(f"outputs/{classifier}/physiology.pt is missing: train it with ventflow.guidance.physiology")
        common = ("-m", "ventflow.evaluate", "--split", "val", "--shared-path-from", "re_v21",
                  "--max-maintain", "50", *EVAL, *device)
        if not (OUTPUTS / "re_v21" / "heldout_queries_val_sharedpath_re_v21_mm50_grid.csv.gz").is_file():
            run(*common, "--run", "re_v21")  # direct conditioning, the same run as --exp2-shared-path
        evaluate_guidance(common, base, classifier)
        if not (OUTPUTS / "baseline_locf_extubation_val.csv.gz").is_file():
            run("scripts/extubation_locf.py", "--split", "val")
        run("scripts/summarize_exp2.py", "--split", "val", "--design", "pathfree", *strength_args)
        return 0

    if args.exp2_references:
        if not args.dry_run and (not complete_run("exp2_fm_base") or not GP.is_file()):
            parser.error("--exp2-references requires exp2_fm_base and its GP noise settings")
        gp_args = ("--fm-noise", "gp", "--fm-noise-params", str(GP))
        weighted = f"exp2_fm_base_w{EXT_WEIGHT:g}"
        if not complete_run(weighted):
            run("-m", "ventflow.train", "--run", weighted, *TRAIN, *FM, *gp_args,
                "--ext-weight", f"{EXT_WEIGHT:g}", "--history-encoder", "transformer", *device)
        if args.through == "train":
            return 0
        common = ("-m", "ventflow.evaluate", "--split", "val", *EVAL, *device)
        # Re-run direct conditioning too: the first-hour filter now accepts death at +1h, and every arm writes
        # per-case event probabilities so the summary can compare methods on the same cases.
        run(*common, "--run", "re_v21")
        # Direct conditioning already takes the decision as input; without the first-hour filter it keeps
        # reintubation within the first hour, which about 1.6% of actual extubations show.
        run(*common, "--run", "re_v21", "--no-filter")
        # Classifier guidance on the decision-free state chain: the decision is the first support state, so the
        # classifier is the indicator of that state and guidance constrains the first step (A.5).
        for base in ("exp2_fm_base", weighted):
            run(*common, "--run", base, "--constrained")
        if not (OUTPUTS / "baseline_locf_extubation_val.csv.gz").is_file():
            run("scripts/extubation_locf.py", "--split", "val")  # decision-matched probabilistic LOCF
        run("scripts/summarize_exp2.py", "--split", "val", "--design", "constrained")
        return 0

    required = (
        "m1/cases.parquet", "m1/raw/stays.parquet", "m1/raw/ventilation.parquet",
        "m2/hourly_states.parquet", "m2/fio2_effective.parquet", "m2/obs_text.parquet",
    )
    missing = [str(DATA / name) for name in required if not (DATA / name).is_file()]
    if missing and not args.dry_run:
        raise SystemExit("Base cohort files are missing:\n" + "\n".join(missing))

    m2 = DATA / "m2"
    refresh_obs = not all((m2 / f"{name}.parquet").is_file()
                          for name in ("obs_chart", "ne_equivalent")) or not has_labs()
    missing_extra = [name for name in EXTRA_INPUTS if not (m2 / "extra" / f"{name}.parquet").is_file()]
    if refresh_obs:
        run("-m", "ventflow.data.observations")
    if missing_extra:
        run("-m", "ventflow.data.extra_inputs", "--only", *missing_extra)
    therapy_outputs = [m2 / name for name in ("therapy_case_hourly.npy", "therapy_obs.parquet")]
    therapy_inputs = [
        DATA / "m1/cases.parquet", m2 / "hourly_states.parquet", m2 / "fio2_effective.parquet",
        m2 / "obs_chart.parquet", m2 / "ne_equivalent.parquet",
        *(m2 / "extra" / f"{name}.parquet" for name in ("sedation", "fluids", "nmb")),
    ]
    stale_therapy = not all(path.is_file() for path in therapy_outputs) or any(
        path.is_file() and path.stat().st_mtime_ns > min(out.stat().st_mtime_ns for out in therapy_outputs)
        for path in therapy_inputs
    )
    if refresh_obs or missing_extra or stale_therapy:
        run("-m", "ventflow.data.therapy")
    if not args.dry_run and not has_labs():
        raise SystemExit("The observation files still lack platelets, bilirubin or glucose.")
    if args.through == "prepare":
        return 0

    # FM 검증 손실은 40 epoch 안에 평평해지고 NF는 30 epoch 뒤 과적합하므로 층 수 재학습은 40 epoch로 한다.
    train40 = tuple("40" if previous == "--epochs" else value for previous, value in zip(("",) + TRAIN, TRAIN))
    gp_noise = ("--fm-noise", "gp", "--fm-noise-params", str(GP))

    if args.exp2_layers is not None:
        if args.exp2_layers < 1:
            parser.error("--exp2-layers must be positive")
        if not args.dry_run and not GP.is_file():
            parser.error("--exp2-layers requires the existing GP noise settings")
        suffix = f"_l{args.exp2_layers}"
        layers = ("--enc-layers", str(args.exp2_layers), "--history-encoder", "transformer")
        direct = f"re_v21{suffix}"
        base, weighted = f"exp2_fm_base{suffix}", f"exp2_fm_base_w{EXT_WEIGHT:g}{suffix}"
        if not complete_run(direct):
            run("-m", "ventflow.train", "--run", direct, *train40, *DIRECT, *FM, *gp_noise, *layers, *device)
        if not complete_run(base):
            run("-m", "ventflow.train", "--run", base, *train40, *FM, *gp_noise, *layers, *device)
        if not complete_run(weighted):
            run("-m", "ventflow.train", "--run", weighted, *train40, *FM, *gp_noise,
                "--ext-weight", f"{EXT_WEIGHT:g}", *layers, *device)
        if args.through in ("prepare", "train"):
            return 0
        common = ("-m", "ventflow.evaluate", "--split", "val", *EVAL, *device)
        run(*common, "--run", direct)
        run(*common, "--run", direct, "--no-filter")
        for model in (base, weighted):
            run(*common, "--run", model, "--constrained")
        if not (OUTPUTS / "baseline_locf_extubation_val.csv.gz").is_file():
            run("scripts/extubation_locf.py", "--split", "val")  # decision-matched probabilistic LOCF
        run("scripts/summarize_exp2.py", "--split", "val", "--design", "constrained", "--run-suffix", suffix)
        return 0

    if args.exp1_layers is not None:
        if args.exp1_layers < 1:
            parser.error("--exp1-layers must be positive")
        if not args.dry_run and not GP.is_file():
            parser.error("--exp1-layers requires the existing GP noise settings")
        suffix = f"_l{args.exp1_layers}"
        layers = ("--enc-layers", str(args.exp1_layers))
        train = train40
        fm, nf_flow, nf, grafiti = (f"{name}{suffix}" for name in ("re_v21", "exp1_nf_flow", "exp1_nf", "grafiti_nf"))
        if not complete_run(fm):
            run("-m", "ventflow.train", "--run", fm, *train, *DIRECT, *FM, "--fm-noise", "gp",
                "--fm-noise-params", str(GP), "--history-encoder", "transformer", *layers, *device)
        if not complete_run(nf_flow):
            run("-m", "ventflow.train", "--run", nf_flow, *train, *DIRECT, "--generator", "nf",
                "--history-encoder", "transformer", *layers, *device)
        if not complete_run(nf):
            run("scripts/compose_checkpoint.py", "--path-from", fm, "--flow-from", nf_flow,
                "--run", nf, "--allow-generator-change")
        if not complete_run(grafiti):
            run("-m", "ventflow.train", "--run", grafiti, *train, *DIRECT, "--generator", "nf",
                "--history-encoder", "grafiti-original", *layers, *device)
        if args.through not in ("prepare", "train"):
            split = "test" if args.through == "test" else "val"
            for name in (fm, nf, grafiti):
                run("-m", "ventflow.evaluate", "--run", name, "--split", split, *EVAL, *device)
        return 0

    if args.grafiti_nf_fm:
        if not args.dry_run and not GP.is_file():
            parser.error("--grafiti-nf-fm requires the existing GP noise settings")
        generators = {
            "grafiti_fm": (*FM, "--fm-noise", "gp", "--fm-noise-params", str(GP)),
            "grafiti_nf": ("--generator", "nf"),
        }
        for name, options in generators.items():
            if not complete_run(name):
                run("-m", "ventflow.train", "--run", name, *TRAIN, *DIRECT, *options,
                    "--history-encoder", "grafiti-original", *device)
        if args.through != "train":
            split = "test" if args.through == "test" else "val"
            for name in generators:
                run("-m", "ventflow.evaluate", "--run", name, "--split", split, *EVAL, *device)
        return 0

    direct_ready = complete_run("re_v21")
    if not GP.is_file():
        if direct_ready:
            raise SystemExit(f"Restore {GP} from the same experiment as the existing re_v21 checkpoint.")
        reference = "re_v13" if (OUTPUTS / "re_v13" / "model.pt").is_file() else "exp_fm_iid_reference"
        if reference == "exp_fm_iid_reference" and not complete_run(reference):
            run("-m", "ventflow.train", "--run", reference, *TRAIN, *DIRECT, *FM, "--history-encoder", "transformer", *device)
        if not args.dry_run:
            GP.parent.mkdir(parents=True, exist_ok=True)
        run("-m", "ventflow.fit_fm_noise", "--run", reference, "--cross", "--no-nugget",
            "--max-history", "1536", "--out", str(GP), *device)
    gp_args = ("--fm-noise", "gp", "--fm-noise-params", str(GP))
    if not direct_ready:
        run("-m", "ventflow.train", "--run", "re_v21", *TRAIN, *DIRECT, *FM, *gp_args,
            "--history-encoder", "transformer", *device)
    if not complete_run("exp1_nf_flow"):
        run("-m", "ventflow.train", "--run", "exp1_nf_flow", *TRAIN, *DIRECT, "--generator", "nf",
            "--history-encoder", "transformer", *device)
    if not complete_run("exp1_nf"):
        run("scripts/compose_checkpoint.py", "--path-from", "re_v21", "--flow-from", "exp1_nf_flow",
            "--run", "exp1_nf", "--allow-generator-change")
    if not complete_run("exp2_fm_base"):
        run("-m", "ventflow.train", "--run", "exp2_fm_base", *TRAIN, *FM, *gp_args,
            "--history-encoder", "transformer", *device)
    if args.through == "train":
        return 0

    validation_outputs = [OUTPUTS / "re_v21" / "heldout_state_brier_val_grid.csv",
                          OUTPUTS / "exp2_fm_base" / "heldout_state_brier_val_constrained_grid.csv"]
    if args.through == "validation" or not all(path.is_file() for path in validation_outputs):
        run("-m", "ventflow.evaluate", "--run", "re_v21", "--split", "val", *EVAL, *device)
        run("-m", "ventflow.evaluate", "--run", "exp2_fm_base", "--constrained", "--split", "val", *EVAL, *device)
    if args.physiology_guidance:
        classifier = "exp2_physiology"
        if not (OUTPUTS / classifier / "physiology.pt").is_file():
            run("-m", "ventflow.guidance.physiology", "--base", "exp2_fm_base", "--run", classifier, *device)
        for base in ("exp2_fm_base", "re_v21"):
            common = ("-m", "ventflow.evaluate", "--run", base, "--split", "val",
                      "--physiology-comparison", *EVAL, *device)
            run(*common)
            run(*common, "--physiology-classifier", classifier)
    if args.through == "test":
        run("-m", "ventflow.evaluate", "--run", "exp1_nf", "--split", "test", *EVAL, *device)
        run("-m", "ventflow.evaluate", "--run", "re_v21", "--split", "test", *EVAL, *device)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"Experiment stage failed (exit status {error.returncode}).") from error
