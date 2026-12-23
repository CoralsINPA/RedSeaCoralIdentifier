"""Command line: `python -m coralid <command> --config <file>`.

Every command is a thin wrapper over a library function. All read the run's config (for example
`configs/iou60_sta55_pts32.yaml`) and the data root (`--data-root`, `paths.data_root` or
`$CORALID_DATA_ROOT`). None of them overwrites a file: a result that exists is loaded or left
alone, and the long jobs resume where they stopped.

- `segment`: reads the photos and the CoralSCOP checkpoint (a GPU); creates `json/<stem>.json`
  for the photos that have none, and a log in `segmentation/`.
- `build-manifest`: reads the mask JSONs and photos; creates `manifest/manifest.parquet` (and its
  `.meta.json`), with progress in `manifest/parts/`.
- `zero-shot`: reads the manifest, JSONs and photos (a GPU); creates the baseline's `predictions/`
  and `features/` files.
- `evaluate`: reads the baseline, the manifest and the expert set; creates a folder in `reports/`.
- `export-review`: reads the baseline and the manifest; creates `reviews/exports/` (to hand out)
  and `reviews/keys/` (private).
- `train-probe`: reads a features file and a labels table; creates a folder in `reports/`.
- `explore-embed` (exploration, not part of the pipeline): reads the manifest, JSONs and photos
  (a GPU); creates `features/<model>__masked_square.npz`. It imports `coralid.explore` only when
  it runs.

Exit code: 0 when done, 2 when the command could not finish (the message says why; for the
resumable jobs, run the same command again).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence

from coralid import __version__
from coralid.baseline import BaselineError, BaselineIncomplete, run_baseline
from coralid.config import Config, ConfigError, load_config
from coralid.jobs import (
    JobError,
    ManifestIncomplete,
    build_manifest,
    evaluate_baseline,
    export_blind_review,
    export_labels,
    final_answers,
    train_probe,
)
from coralid.probe import ProbeError
from coralid.reports import probe_report_lines
from coralid.review_source import ReviewSourceError, baseline_source
from coralid.segmentation import (
    SegmentationError,
    list_images,
    plan_segmentation,
    run_segmentation,
)

_INCOMPLETE = (BaselineIncomplete, ManifestIncomplete)
_STOPPED = (
    BaselineError,
    SegmentationError,
    JobError,
    ProbeError,
    ReviewSourceError,
    ConfigError,
    FileNotFoundError,
    FileExistsError,
)


def _command(
    commands: argparse._SubParsersAction, name: str, help_text: str, description: str
) -> argparse.ArgumentParser:
    """Add a subcommand with the options every command has."""
    parser = commands.add_parser(name, help=help_text, description=description)
    parser.add_argument(
        "--config", required=True, help="a run config such as configs/iou60_sta55_pts32.yaml"
    )
    parser.add_argument(
        "--data-root", help="the data folder (default: paths.data_root or $CORALID_DATA_ROOT)"
    )
    parser.add_argument("--quiet", action="store_true", help="no progress bar")
    return parser


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of `python -m coralid`."""
    parser = argparse.ArgumentParser(prog="coralid", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"coralid {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    seg = _command(
        commands,
        "segment",
        "create the missing mask JSONs with CoralSCOP (never touches an existing JSON)",
        "Segment every photo that has no JSON yet and write json/<stem>.json for it. A photo "
        "whose JSON exists is skipped and the file is never rewritten, so this is safe on the "
        "active run (to redo a photo, move its JSON aside first). Errors go to "
        "segmentation/segment.failures.jsonl (no JSON is written, the next run retries); a photo "
        "with no masks gets an empty JSON with the note 'no masks'. "
        "Needs the vendored CoralSCOP (git submodule update --init), its checkpoint "
        "(sam.checkpoint) and a GPU.",
    )
    seg.add_argument("--limit", type=int, help="segment at most this many photos in this run")
    seg.add_argument("--images", nargs="+", metavar="NAME", help="only these photos")
    seg.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    seg.add_argument(
        "--save-features",
        action="store_true",
        help="also keep CoralSCOP's cate_preds and fc_features in segmentation/extras/",
    )
    seg.add_argument(
        "--dry-run", action="store_true", help="only say how many photos need a JSON; load nothing"
    )

    man = _command(
        commands,
        "build-manifest",
        "build the run's manifest of masks, filter decisions and sharpness",
        "Build manifest/manifest.parquet: one row per mask with the area, aspect, containment, "
        "visibility and sharpness decisions and their reasons. Resumable (manifest/parts/), "
        "written only when every photo is done, never over an existing manifest (it is loaded "
        "if its filter and crop settings match the config, else this stops).",
    )
    man.add_argument(
        "--geometric",
        action="store_true",
        help="no photos: area, aspect and containment only, to manifest/manifest_geometric.parquet",
    )

    _command(
        commands,
        "zero-shot",
        "classify every kept crop of the run's manifest and save predictions and embeddings",
        "Classify every kept crop of the run's manifest with the configured model, prompts "
        "and label set. Writes predictions/<model>__<prompts>__<labels>__all.parquet and "
        "features/<model>__<crop mode>.npz (each with a .meta.json) under the run folder. "
        "Resumable: finished images are kept in predictions/parts/ and a failed image is "
        "retried on the next run. Never overwrites: if the results exist it loads them.",
    )

    ev = _command(
        commands,
        "evaluate",
        "score the saved baseline against the expert set and the survey counts",
        "Evaluate predictions/<model>__...__all.parquet against the expert set (all rows, "
        "landscape rows, portrait rows) and the ground-truth genus counts, and write the report "
        "as a new folder under reports/.",
    )
    ev.add_argument(
        "--expert-csv", help="the expert set (default: <run>/assaf_expert_test_set.csv)"
    )

    rev = _command(
        commands,
        "export-review",
        "write a blind review sheet of one genus (hand-out files and a hidden key)",
        "Sample crops the 20-genus baseline calls the genus plus random others, with no model "
        "output shown, and write the sheets and PDFs to reviews/exports/ (hand these out) and "
        "the answer key to reviews/keys/ (keep it private). Draws only from the saved baseline "
        "and stops if its meta file does not say label set hard20 and the config's model and "
        "prompt set; the source is recorded in the key's meta file.",
    )
    rev.add_argument("--genus", default="Millepora", help="the genus to review (default Millepora)")
    rev.add_argument("--n-pred", type=int, default=150, help="crops the baseline calls the genus")
    rev.add_argument("--n-other", type=int, default=150, help="crops it called something else")
    rev.add_argument("--n-assaf", type=int, default=40, help="crops on the expert's sheet")
    rev.add_argument("--seed", type=int, default=0)
    rev.add_argument("--no-pdf", action="store_true", help="write the CSV sheets only")

    pr = _command(
        commands,
        "train-probe",
        "train a linear probe on stored embeddings and report held-out accuracy",
        "Logistic regression on features/<probe.features>.npz, trained on a labels table you "
        "give (image_name, coral_id and a genus column), cross-validated by photo. Writes a new "
        "folder under reports/ with held-out accuracy, per-genus precision and recall and the "
        "confusion matrix. It never makes labels and never reports training accuracy.",
    )
    pr.add_argument("--labels", help="the labels table, CSV or parquet (default: probe.labels)")
    pr.add_argument("--label-column", help="the genus column of the labels (default: genus)")
    pr.add_argument("--features", help="features file stem in <run>/features/")
    pr.add_argument("--n-splits", type=int, help="cross-validation folds (default 5)")
    pr.add_argument("--C", type=float, help="inverse regularization strength (default 1.0)")
    pr.add_argument("--class-weight", choices=["balanced", "none"], help="default balanced")
    pr.add_argument("--no-standardize", action="store_true", help="skip feature scaling")
    pr.add_argument("--no-zero-shot", action="store_true", help="skip the zero-shot comparison")
    pr.add_argument("--name", help="report name (default: the features stem)")

    _command(
        commands,
        "final",
        "write the run's final answers: one row per crop with every adopted rule applied",
        "Apply the adopted rules to the saved baseline (Favia merged into Dipsastraea, close "
        "calls flagged, Pavona answered only at P >= 0.95, low-reliability flag, the "
        "gatekeeper's stored decisions) and write a new reports/final_<date>/ folder: "
        "final_answers.csv/.parquet (a genus, not_coral or unidentifiable per crop), "
        "genus_mix.csv (against the survey counts), per_photo_counts.csv, summary.json and a "
        "README. Needs the baseline and the gatekeeper's score table; never overwrites.",
    )

    lab = _command(
        commands,
        "export-labels",
        "write a blind labelling set for the expert round (pictures, labelling page, key)",
        "Draw genus answers from the newest reports/final_*/ table, stratified by answered genus "
        "and heavier on the massive look-alike genera, never Assaf's test crops; cut two "
        "pictures per crop; write labeling/label_set_<date>/ (index.html, items.js, items.json, "
        "img/, the private key.csv) and a zip for the labellers without the key. Never overwrites.",
    )
    lab.add_argument("--n", type=int, help="crops to draw (default 200)")
    lab.add_argument("--seed", type=int, help="random seed (default 20261220)")
    lab.add_argument(
        "--extend",
        help="an earlier set under labeling/ (e.g. label_set_2026-12-20): keep its crops and item "
        "numbers, draw only the rest",
    )

    emb = _command(
        commands,
        "explore-embed",
        "EXPLORATION, not part of the pipeline: DINO embeddings of every kept mask",
        "EXPLORATION, not part of the pipeline (nothing else needs its output). Embed every "
        "keep == True row of the manifest with DINOv2 ViT-S/14 or DinoVdeau-large and write "
        "features/<model>__masked_square.npz (uids and raw float32 features) with a .meta.json. "
        "Resumable (features/parts/), written only when every photo is done, never over an "
        "existing file. The pipeline's own embeddings come from zero-shot. Needs the "
        "'dino' extra and a GPU.",
    )
    emb.add_argument("--model", help="dinov2-s14 or dinovdeau-l (default: explore.model)")
    emb.add_argument("--batch-size", type=int, help="override the model's own batch size")
    return parser


def _config(args: argparse.Namespace) -> Config:
    cfg = load_config(args.config)
    if args.data_root:
        cfg.paths.data_root = args.data_root
    return cfg


# --------------------------------------------------------------------------- the commands


def _segment(args: argparse.Namespace) -> int:
    cfg = _config(args)
    if args.save_features:
        cfg.sam.save_features = True
    if args.dry_run:
        images = list_images(cfg.images_dir)
        plan = plan_segmentation(images, cfg.json_dir)
        print(
            f"{len(images)} photos: {len(plan.done)} have a JSON (never rewritten), "
            f"{len(plan.todo)} to segment"
        )
        return 0
    result = run_segmentation(
        cfg,
        image_names=args.images,
        limit=args.limit,
        device=args.device,
        progress=not args.quiet,
    )
    print(
        f"{result.n_images} photos: {result.n_already_done} already had a JSON (untouched), "
        f"{len(result.written)} written ({result.n_empty} with no masks), "
        f"{result.n_remaining} still without one"
    )
    print(f"  mask JSONs: {cfg.json_dir}")
    if result.failures:
        shown = "; ".join(f"{f['image']}: {f['error']}" for f in result.failures[:5])
        print(f"INCOMPLETE: {len(result.failures)} photo(s) failed ({shown})", file=sys.stderr)
        return 2
    return 0


def _build_manifest(args: argparse.Namespace) -> int:
    result = build_manifest(_config(args), geometric=args.geometric, progress=not args.quiet)
    table = result.manifest
    verb = "Loaded the saved manifest" if result.status == "already_done" else "Wrote"
    kept = f", {int(table['keep'].sum())} kept" if "keep" in table.columns else ""
    print(f"{verb}: {len(table)} masks on {table['image_name'].nunique()} photos{kept}")
    column = "reject_reason" if "keep" in table.columns else "stage1_reason"
    reasons = table[column].fillna("kept").value_counts()
    print("  " + ", ".join(f"{k} {v}" for k, v in reasons.items()))
    print(f"  manifest: {result.path}")
    return 0


def _explore_embed(args: argparse.Namespace) -> int:
    from coralid.explore.embed import EmbedError, EmbedIncomplete, run_embeddings

    cfg = _config(args)
    if args.batch_size:
        cfg.explore.batch_size = args.batch_size
    try:
        result = run_embeddings(cfg, args.model, progress=not args.quiet)
    except EmbedIncomplete as err:
        print(f"INCOMPLETE: {err}", file=sys.stderr)
        return 2
    except EmbedError as err:
        print(f"STOPPED: {err}", file=sys.stderr)
        return 2
    verb = "Loaded the saved features" if result.status == "already_done" else "Wrote"
    print(f"{verb}: {len(result.uids)} crops, {result.features.shape[1]} dimensions")
    print(f"  features: {result.paths.features}")
    return 0


def _zero_shot(args: argparse.Namespace) -> int:
    result = run_baseline(_config(args), progress=not args.quiet)
    verb = "Loaded the saved baseline" if result.status == "already_done" else "Wrote"
    print(f"{verb}: {len(result.predictions)} crops")
    print(f"  predictions: {result.paths.predictions}")
    print(f"  features:    {result.paths.features}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    report, folder = evaluate_baseline(_config(args), args.expert_csv)
    print("Expert set, the saved baseline, in the label set (Wilson 95% interval):")
    for group, evaluation in report.expert_new.items():
        acc = evaluation.accuracy_in_set
        low, high = acc["ci95"] or (float("nan"), float("nan"))
        share = acc["accuracy"] if acc["accuracy"] is not None else float("nan")
        print(
            f"  {group:9} correct {acc['correct']}/{acc['total']} = {share:.3f} "
            f"({low:.3f}-{high:.3f}) | {evaluation.status_counts}"
        )
    print(f"  report: {folder}")
    return 0


def _export_review(args: argparse.Namespace) -> int:
    cfg = _config(args)
    review, files = export_blind_review(
        cfg,
        args.genus,
        n_pred=args.n_pred,
        n_other=args.n_other,
        n_assaf=args.n_assaf,
        seed=args.seed,
        pdf=not args.no_pdf,
    )
    print(f"Wrote a blind review of {args.genus}: {review.meta['n_on_sheet']} crops, drawn from")
    for line in baseline_source(cfg).lines():
        print(f"  {line}")
    for what, path in files.items():
        print(f"  {what:12} {path}")
    print(f"Hand out {cfg.reviews_dir / 'exports'}. KEEP {cfg.reviews_dir / 'keys'} PRIVATE.")
    return 0


def _train_probe(args: argparse.Namespace) -> int:
    cfg = _config(args)
    p = cfg.probe
    p.label_column = args.label_column or p.label_column
    p.features = args.features or p.features
    p.n_splits = args.n_splits or p.n_splits
    p.C = args.C if args.C is not None else p.C
    if args.class_weight:
        p.class_weight = None if args.class_weight == "none" else args.class_weight
    p.standardize = p.standardize and not args.no_standardize
    report, data, folder = train_probe(
        cfg, args.labels, name=args.name, compare_zero_shot=not args.no_zero_shot
    )
    for line in probe_report_lines(report, data.dropped):
        print(line)
    print(f"  report: {folder}")
    return 0


def _final(args: argparse.Namespace) -> int:
    out = final_answers(_config(args))
    s = out.summary
    print(
        f"final answers: {s['crops']} crops in {s['photos']} photos | genus {s['genus_answers']}"
        f" | not_coral {s['not_coral']} | unidentifiable {s['unidentifiable']}"
    )
    if "survey_distance" in s:
        print(f"  survey distance of the genus mix: {s['survey_distance']:.3f}")
    print(f"  folder: {out.folder}")
    return 0


def _export_labels(args: argparse.Namespace) -> int:
    folder, archive = export_labels(_config(args), args.n, args.seed, extend=args.extend)
    print(f"labelling set: {folder}")
    print(f"  for the labellers (no key): {archive}")
    print(f"  keep private: {folder / 'key.csv'}")
    return 0


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "segment": _segment,
    "build-manifest": _build_manifest,
    "explore-embed": _explore_embed,
    "zero-shot": _zero_shot,
    "evaluate": _evaluate,
    "export-review": _export_review,
    "train-probe": _train_probe,
    "final": _final,
    "export-labels": _export_labels,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run a command and return the process exit code (0 done, 2 incomplete or refused)."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        return COMMANDS[args.command](args)
    except _INCOMPLETE as err:
        print(f"INCOMPLETE: {err}", file=sys.stderr)
        return 2
    except _STOPPED as err:
        print(f"STOPPED: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
