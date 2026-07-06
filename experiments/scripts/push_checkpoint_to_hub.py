"""Convert a MolmoAct2 training checkpoint to HuggingFace format and push it to the Hub.

Typical usage (run on a node with internet, e.g. the Fir login node):

    # Point at a run dir; picks the latest `stepN-merged` automatically
    python scripts/push_checkpoint_to_hub.py \
        checkpoints/finetune/molmoact2-no-depth-aloha-loraft \
        --repo-id NatashaYang/molmoact2-no-depth-aloha-loraft

    # Or point at a specific merged checkpoint
    python scripts/push_checkpoint_to_hub.py \
        checkpoints/finetune/molmoact2-no-depth-aloha-loraft/step12000-merged \
        --repo-id NatashaYang/molmoact2-no-depth-aloha-loraft --private

The checkpoint is first converted into the HF `MolmoAct2ForConditionalGeneration`
layout (safetensors weights + remote code + processor/tokenizer + norm_stats.json)
using the same code path as `olmo.hf_model.convert_molmoact2_to_hf`, so the result
loads exactly like the released `allenai/MolmoAct2-*` checkpoints. Pass `--raw` to
skip conversion and upload the native checkpoint files as-is.

Notes
-----
* For LoRA runs, the `stepN-merged` directory is the complete, self-contained model
  (base weights + merged adapters + action expert). The bare `stepN` (sharded) dir
  only holds the trainable params and cannot be converted on its own.
* Conversion is done in fp32 on CPU (mirrors the official converter) and needs a lot
  of host RAM (~2x the checkpoint size) plus disk for the HF output (~2x as well,
  since fp32). The host servers down-cast to bf16 at load time.
* Uploading needs network access. If `HF_HUB_OFFLINE` is set (the finetune jobs set
  it), unset it before running this. Auth comes from `--token`, `HF_TOKEN`,
  `HF_ACCESS_TOKEN`, or a prior `huggingface-cli login`.
"""

import argparse
import logging
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
repo_root_str = str(REPO_ROOT)
if repo_root_str not in sys.path:
    sys.path.insert(0, repo_root_str)

from huggingface_hub import HfApi

from olmo.util import prepare_cli_environment

logger = logging.getLogger(__name__)

# Files/dirs we never want to upload from a converted or raw checkpoint.
IGNORE_PATTERNS = ["**/__pycache__/**", "*.tmp", "*.log", ".git/**", ".gitattributes"]


def _has_model_pt(path: Path) -> bool:
    return (path / "model.pt").is_file()


def _has_sharded_model(path: Path) -> bool:
    mo = path / "model_and_optim"
    return mo.is_dir() and any(mo.iterdir())


def resolve_checkpoint(checkpoint_dir: str, step: int | None) -> str:
    """Resolve a user-supplied path to a native checkpoint dir we can convert.

    Accepts either a concrete checkpoint dir (containing `model.pt` or a
    `model_and_optim/` shard set) or a *run* dir containing `stepN` /
    `stepN-merged` subdirs, in which case the latest merged checkpoint is chosen
    (or the one matching `--step`).
    """
    path = Path(checkpoint_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist or is not a directory: {path}")

    # Case 1: already a concrete checkpoint directory.
    if _has_model_pt(path) or _has_sharded_model(path):
        if step is not None:
            logger.warning("--step ignored: %s is already a concrete checkpoint dir.", path)
        return str(path)

    # Case 2: a run directory holding stepN / stepN-merged children.
    merged: dict[int, Path] = {}
    sharded: dict[int, Path] = {}
    for child in path.iterdir():
        if not child.is_dir():
            continue
        m = re.fullmatch(r"step(\d+)-merged", child.name)
        if m:
            merged[int(m.group(1))] = child
            continue
        m = re.fullmatch(r"step(\d+)", child.name)
        if m:
            sharded[int(m.group(1))] = child

    if step is not None:
        if step in merged:
            return str(merged[step])
        if step in sharded:
            logger.warning(
                "No step%d-merged found; using sharded step%d. This only works for "
                "full (non-LoRA) finetunes — LoRA steps need the -merged checkpoint.",
                step, step,
            )
            return str(sharded[step])
        raise FileNotFoundError(f"No step{step}(-merged) checkpoint under {path}")

    if merged:
        best = max(merged)
        logger.info("Selected latest merged checkpoint: step%d", best)
        return str(merged[best])
    if sharded:
        best = max(sharded)
        logger.warning(
            "No *-merged checkpoint under %s; falling back to sharded step%d. This "
            "only works for full (non-LoRA) finetunes.",
            path, best,
        )
        return str(sharded[best])

    raise FileNotFoundError(
        f"{path} is not a checkpoint and contains no stepN/stepN-merged checkpoints."
    )


def maybe_write_model_card(output_dir: str, repo_id: str, source_checkpoint: str) -> None:
    readme = Path(output_dir) / "README.md"
    if readme.exists():
        return
    card = (
        "---\n"
        "library_name: transformers\n"
        "pipeline_tag: robotics\n"
        "tags:\n"
        "- molmoact2\n"
        "- robotics\n"
        "- lerobot\n"
        "---\n\n"
        f"# {repo_id.split('/')[-1]}\n\n"
        "MolmoAct2 fine-tuned checkpoint, exported to HuggingFace format with "
        "`scripts/push_checkpoint_to_hub.py`.\n\n"
        f"Converted from training checkpoint `{os.path.basename(source_checkpoint.rstrip('/'))}`.\n\n"
        "Load with `AutoModelForImageTextToText.from_pretrained(..., trust_remote_code=True)`; "
        "see the MolmoAct2 host servers for the inference wire format.\n"
    )
    readme.write_text(card, encoding="utf-8")
    logger.info("Wrote a minimal model card to %s", readme)


def upload_folder(
    api: HfApi,
    folder_path: str,
    repo_id: str,
    private: bool,
    revision: str | None,
    commit_message: str,
) -> None:
    repo_id = api.create_repo(repo_id=repo_id, private=private, exist_ok=True, repo_type="model").repo_id
    if revision:
        api.create_branch(repo_id=repo_id, branch=revision, exist_ok=True)
    logger.info("Uploading %s -> %s%s", folder_path, repo_id, f"@{revision}" if revision else "")
    commit_info = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=folder_path,
        revision=revision,
        commit_message=commit_message,
        ignore_patterns=IGNORE_PATTERNS,
    )
    logger.info("Done. Model available at %s", commit_info.repo_url.url)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a MolmoAct2 checkpoint to HF format and push it to the Hub."
    )
    parser.add_argument(
        "checkpoint_dir",
        help="Run dir (e.g. checkpoints/finetune/<run>) or a concrete stepN-merged dir.",
    )
    parser.add_argument("--repo-id", required=True, help="Target Hub repo, e.g. user/model-name.")
    parser.add_argument("--step", type=int, default=None, help="Select a specific step when passing a run dir.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Where to write the converted HF checkpoint (default: <checkpoint>-hf next to the source).",
    )
    parser.add_argument("--private", action="store_true", help="Create the repo as private.")
    parser.add_argument("--revision", default=None, help="Branch to push to (created if missing).")
    parser.add_argument("--commit-message", default="Upload MolmoAct2 checkpoint", help="Commit message.")
    parser.add_argument("--token", default=None, help="HF token (else HF_TOKEN / HF_ACCESS_TOKEN / login cache).")
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Skip HF conversion; upload the native checkpoint files (model.pt/model_and_optim + config.yaml) as-is.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Convert but do not upload.")
    # Passthrough options for the HF converter.
    parser.add_argument("--attn-implementation", default="sdpa", choices=["eager", "sdpa", "flash_attention_2"])
    parser.add_argument("--override-max-model-len", type=int, default=36864)
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument(
        "--add-action-expert",
        default=True,
        type=lambda v: str(v).lower() not in {"0", "false", "no", "n", "f"},
        help="Include the action expert in the HF export (default: true).",
    )
    args = parser.parse_args()

    prepare_cli_environment()

    if not (args.dry_run or args.raw) and os.environ.get("HF_HUB_OFFLINE") in {"1", "true", "True"}:
        raise RuntimeError(
            "HF_HUB_OFFLINE is set — uploading needs network access. Unset it (and "
            "TRANSFORMERS_OFFLINE) and run on a node with internet (e.g. the login node)."
        )

    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HF_ACCESS_TOKEN")
    api = HfApi(token=token)

    resolved = resolve_checkpoint(args.checkpoint_dir, args.step)
    logger.info("Using checkpoint: %s", resolved)

    if args.raw:
        if args.dry_run:
            logger.info("[dry-run] Would upload raw checkpoint %s to %s", resolved, args.repo_id)
            return
        upload_folder(api, resolved, args.repo_id, args.private, args.revision, args.commit_message)
        return

    output_dir = args.output_dir or f"{resolved.rstrip('/')}-hf"
    os.makedirs(output_dir, exist_ok=True)

    # Import lazily so `--raw` / `--help` don't pay the heavy model-import cost.
    from olmo.hf_model.convert_molmoact2_to_hf import save as convert_save

    logger.info("Converting %s -> HF format at %s", resolved, output_dir)
    convert_save(
        resolved,
        output_dir,
        args.attn_implementation,
        args.override_max_model_len,
        args.max_shard_size,
        add_action_expert=args.add_action_expert,
    )
    maybe_write_model_card(output_dir, args.repo_id, resolved)

    if args.dry_run:
        logger.info("[dry-run] Converted checkpoint ready at %s (not uploaded).", output_dir)
        return

    upload_folder(api, output_dir, args.repo_id, args.private, args.revision, args.commit_message)


if __name__ == "__main__":
    main()
