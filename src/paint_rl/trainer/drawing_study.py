"""Verified drawing demonstrations, adapter training, and matched evaluation."""

from contextlib import nullcontext
from hashlib import sha256
import html
import json
from pathlib import Path
import random
from shutil import copyfile

import torch
from paint_rl.config.prompts import SYSTEM_PROMPT
from paint_rl.rewards.aesthetic import calculate_visual_richness
from paint_rl.trainer.checkpoint_validator import CheckpointValidator
from paint_rl.utils.code_extractor import extract_training_code


def conversation(prompt):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Create generative art in p5.js: {prompt}"},
    ]


def supervised_tokens(tokenizer, row, limit):
    chat = conversation(row["prompt"])
    prefix = tokenizer.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    completion = {"role": "assistant", "content": f"```javascript\n{row['code']}\n```"}
    full = tokenizer.apply_chat_template(chat + [completion], tokenize=True, return_dict=False)
    if full[: len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError("Chat template does not expose an assistant-only target")
    if len(full) > limit:
        raise ValueError(f"{row['id']} needs {len(full)} tokens, limit {limit}")
    return torch.tensor([full]), torch.tensor([[-100] * len(prefix) + full[len(prefix) :]])


def train_studies(policy, rows, directory, state):
    from peft import LoraConfig, get_peft_model

    cfg = policy.config.supervised
    examples = [
        supervised_tokens(policy.tokenizer, row, cfg.max_tokens)
        for row in rows
        if row["split"] == "train"
    ]
    if not examples:
        raise ValueError("No verified training examples")
    model = get_peft_model(
        policy.model,
        LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            target_modules=cfg.lora_targets,
            task_type="CAUSAL_LM",
        ),
    )
    policy.model = model
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.float()
    optimizer = torch.optim.AdamW(trainable, lr=cfg.learning_rate)
    fp16 = policy.device.type == "cuda" and policy._get_dtype() == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    rng = random.Random(policy.config.run.seed)
    steps = 0
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "loss.jsonl").open("w", encoding="utf8") as log:
        for epoch in range(cfg.epochs):
            rng.shuffle(examples)
            for start in range(0, len(examples), cfg.accumulation):
                group = examples[start : start + cfg.accumulation]
                optimizer.zero_grad(set_to_none=True)
                mean_loss = 0.0
                for ids, labels in group:
                    amp = (
                        torch.autocast("cuda", dtype=policy._get_dtype())
                        if policy.device.type == "cuda"
                        else nullcontext()
                    )
                    with amp:
                        loss = model(
                            input_ids=ids.to(policy.device),
                            labels=labels.to(policy.device),
                            use_cache=False,
                        ).loss / len(group)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite supervised loss")
                    mean_loss += loss.detach().float().item()
                    scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
                if not torch.isfinite(norm) and not fp16:
                    raise FloatingPointError("Nonfinite supervised gradients")
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updated = scaler.get_scale() >= previous_scale
                if updated:
                    steps += 1
                record = dict(
                    epoch=epoch + 1,
                    step=steps,
                    updated=updated,
                    loss=mean_loss,
                    grad_norm=float(norm) if torch.isfinite(norm) else None,
                )
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
    if not steps:
        raise RuntimeError("Training produced zero optimizer updates")
    model.gradient_checkpointing_disable()
    model.eval()
    model.save_pretrained(directory)
    policy.tokenizer.save_pretrained(directory)
    weights = directory / "adapter_model.safetensors"
    CheckpointValidator.validate_safetensors(str(weights))
    state = {**state, "steps": steps, "adapter_sha256": sha256(weights.read_bytes()).hexdigest()}
    state_path = directory / "experiment_state.json"
    state_path.write_text(json.dumps(state, indent=2), encoding="utf8")
    CheckpointValidator.validate_experiment_state(str(state_path))
    return state


def load_study_adapter(policy, directory):
    """Reject mismatched weights or base revisions before generating a new sketch."""
    from peft import PeftModel

    directory = Path(directory)
    weights = directory / "adapter_model.safetensors"
    state = CheckpointValidator.validate_experiment_state(directory / "experiment_state.json")
    CheckpointValidator.validate_safetensors(weights)
    if sha256(weights.read_bytes()).hexdigest() != state.get("adapter_sha256"):
        raise ValueError("Adapter checksum mismatch")
    if (
        state.get("base") != policy._resolve_model_id()
        or not state.get("base_revision")
        or state["base_revision"] != getattr(policy.model.config, "_commit_hash", None)
    ):
        raise ValueError("Adapter requires its original base model and revision")
    policy.model = PeftModel.from_pretrained(policy.model, str(directory)).eval()
    return state


def restore_attempts(source, directory, prompts, seeds, *, guided=False, complete=False):
    """Copy an ordered prefix of a study into a new run, keeping all failed attempts."""
    expected = [(p["id"], p["prompt"], seed) for p in prompts for seed in seeds]
    manifest = Path(source) / "samples.jsonl"
    records = [json.loads(line) for line in manifest.read_text(encoding="utf8").splitlines()]
    keys = [(r["id"], r["prompt"], r["seed"]) for r in records]
    if keys != expected[: len(keys)] or (complete and len(records) != len(expected)):
        raise ValueError("Saved samples do not match the expected prompts and seeds")
    from paint_rl.data.guided import OPENING

    prefix = "```javascript\n" + OPENING if guided else ""
    for index, row in enumerate(records):
        if row.get("assistant_prefix", "") != prefix:
            raise ValueError("Saved samples use different generation instructions")
        if row["success"]:
            name = f"sample-{index:03d}.png"
            if row.get("image") != name:
                raise ValueError(f"Unexpected image name for saved attempt {index}")
            copyfile(Path(source) / name, directory / name)
    copyfile(manifest, directory / "samples.jsonl")
    return records


def evaluate(policy, renderer, prompts, directory, *, guided=False, prior=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    policy.model.eval()
    cfg = policy.config
    records = (
        restore_attempts(prior, directory, prompts, cfg.supervised.eval_seeds, guided=guided)
        if prior is not None
        else []
    )
    saved = {(r["id"], r["seed"]) for r in records}
    for row in prompts:
        if guided:
            from paint_rl.data.guided import guided_input

            text, prefix = guided_input(policy.tokenizer, row["prompt"])
        else:
            prefix = ""
            text = policy.tokenizer.apply_chat_template(
                conversation(row["prompt"]), tokenize=False, add_generation_prompt=True
            )
        inputs = policy.tokenizer(text, add_special_tokens=False, return_tensors="pt").to(
            policy.device
        )
        for seed in cfg.supervised.eval_seeds:
            if (row["id"], seed) in saved:
                continue
            torch.manual_seed(seed)
            with torch.inference_mode():
                ids = policy.model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=cfg.generation.temperature,
                    top_p=cfg.generation.top_p,
                    max_new_tokens=cfg.generation.max_new_tokens,
                    pad_token_id=policy.tokenizer.pad_token_id,
                )
            completion = ids[0, inputs.input_ids.shape[1] :]
            raw = policy.tokenizer.decode(completion, skip_special_tokens=True)
            code = extract_training_code(prefix + raw)
            result = renderer.render(code, seed=seed, prompt=row["prompt"], strict=True)
            record = dict(
                id=row["id"],
                prompt=row["prompt"],
                seed=seed,
                raw=raw,
                assistant_prefix=prefix,
                code=code,
                success=result["success"],
                visible=False,
                error=None if result["success"] else result.get("error_classification"),
                detail=(result.get("runtime_error") or "")[:1000],
                tokens=len(completion),
                hit_token_limit=len(completion) == cfg.generation.max_new_tokens,
            )
            if record["error"] in {
                "BROWSER_ERROR",
                "RENDERER_HTTP_ERROR",
                "RENDERER_UNAVAILABLE",
                "RENDERER_PROTOCOL_ERROR",
                "RENDERER_OVERLOAD",
            }:
                raise RuntimeError(f"Renderer infrastructure failed: {record['error']}")
            if result["success"]:
                name = f"sample-{len(records):03d}.png"
                copyfile(result["image_path"], directory / name)
                metrics = calculate_visual_richness(directory / name)
                record.update(
                    image=name,
                    coverage=metrics["coverage_ratio"],
                    visible=not metrics["is_blank"]
                    and metrics["coverage_ratio"] >= cfg.reward.min_coverage,
                )
            records.append(record)
            with (directory / "samples.jsonl").open("a", encoding="utf8") as out:
                out.write(json.dumps(record) + "\n")
    return records


def write_comparison(directory, runs):
    blocks = []
    summary = {}

    def counts(rows):
        totals = {
            key: sum(bool(row[key]) for row in rows)
            for key in ("success", "visible", "hit_token_limit")
        }
        return {**totals, "samples": len(rows)}

    for name, rows in runs.items():
        summary[name] = counts(rows)
        for split, selected in (
            ("transfer", [r for r in rows if r["id"].startswith("transfer-")]),
            (
                "recombination",
                [r for r in rows if r["id"] != "custom" and not r["id"].startswith("transfer-")],
            ),
        ):
            if selected:
                summary[name][split] = counts(selected)
    for comparison in zip(*runs.values(), strict=True):
        if len({(r["id"], r["prompt"], r["seed"]) for r in comparison}) != 1:
            raise ValueError("Mismatched evaluation prompts or seeds")
        row = comparison[0]
        blocks.append(f"<h2>{html.escape(row['prompt'])} · seed {row['seed']}</h2><section>")
        for name, r in zip(runs, comparison):
            img = (
                f'<img src="{name}/{r["image"]}" alt="Rendered sketch">'
                if "image" in r
                else html.escape((r["error"] or "Render failed") + " " + r.get("detail", ""))
            )
            blocks.append(
                f"<article><b>{html.escape(name)}</b><p>{img}</p><details><summary>Program</summary>"
                f"<pre>{html.escape(r['code'] or r.get('raw', ''))}</pre></details></article>"
            )
        blocks.append("</section>")
    style = "body{font:16px system-ui;margin:3%;background:#faf7f1}section{display:flex;gap:1em}article{flex:1;min-width:0}img{width:100%}pre{white-space:pre-wrap}"
    (directory / "comparison.html").write_text(
        "<meta charset=utf-8><title>Drawing comparison</title>"
        + f"<style>{style}</style><h1>Matched drawing samples</h1>"
        + "".join(blocks),
        encoding="utf8",
    )
    (directory / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary
