"""Canonical GRPO trainer for Paint-Code-RL.

Performs real end-to-end training:
generation -> render verification -> multi-signal rewards -> advantages -> loss -> backward -> optimizer step.

Zero fake counters. Zero mock updates.
Supports interactive continuous cyclic training, temperature annealing, and resource saturation.
"""
import os
import sys
import json
import torch

# Neutralize Kaggle's incompatible pre-installed torchao 0.10.0 to prevent PEFT crash
try:
    import torchao
    from packaging import version
    if version.parse(torchao.__version__) < version.parse("0.16.0"):
        import sys
        sys.modules["torchao"] = None
except Exception:
    pass

# Heavy dependencies (transformers, trl, peft, datasets) are imported lazily
# inside their respective methods to prevent 40s module import overhead on Windows/macOS.

from paint_rl.config.prompts import SYSTEM_PROMPT
from paint_rl.utils.code_extractor import extract_training_code


def get_compute_device():
    """Device-agnostic compute device selector (CUDA, Apple MPS, CPU)."""
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if local_rank < torch.cuda.device_count():
            try:
                torch.cuda.set_device(local_rank)
            except Exception:
                pass
            return torch.device(f"cuda:{local_rank}")
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Maximum safe training parameters per device type
_MPS_SAFE_LIMITS = {
    "max_batch_size": 2,
    "max_group_size": 2,
    "max_new_tokens": 320,
}

# Model selection table by device capability
_MODEL_BY_DEVICE = {
    "mps": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "cpu": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
}


def _find_repo_root():
    """Find the repository root by walking up from this file."""
    curr = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        if os.path.exists(os.path.join(curr, "pyproject.toml")):
            return curr
        parent = os.path.dirname(curr)
        if parent == curr:
            break
        curr = parent
    return os.getcwd()


class PaintGRPOTrainer:
    """Canonical GRPO trainer for Paint-Code-RL."""

    def __init__(self, config=None, renderer_service=None):
        self.config = config
        self.device = get_compute_device()
        self.renderer = renderer_service
        self.model = None
        self.tokenizer = None
        self.trainer = None
        self._repo_root = _find_repo_root()

    def select_model_id(self):
        """Select model ID based on available hardware."""
        if self.device.type == "mps":
            return _MODEL_BY_DEVICE["mps"]
        elif self.device.type == "cuda":
            import torch
            try:
                dev_idx = self.device.index if self.device.index is not None else 0
                vram_gb = torch.cuda.get_device_properties(dev_idx).total_memory / 1e9
            except Exception:
                vram_gb = 8.0
            if vram_gb >= 20:
                return "Qwen/Qwen2.5-Coder-7B-Instruct"
            return "Qwen/Qwen2.5-Coder-1.5B-Instruct"
        return _MODEL_BY_DEVICE["cpu"]

    def _resolve_model_id(self):
        """Resolve final model ID, enforcing device constraints."""
        config_model = self.config.model.id if self.config and hasattr(self.config, 'model') and self.config.model else None
        device_model = self.select_model_id()
        
        if self.device.type in ("mps", "cpu"):
            if config_model and config_model != device_model:
                print(f"[INFO] Config model '{config_model}' overridden to "
                      f"'{device_model}' for {self.device.type} compatibility")
            return device_model
        elif self.device.type == "cuda":
            import torch
            try:
                dev_idx = self.device.index if self.device.index is not None else 0
                vram_gb = torch.cuda.get_device_properties(dev_idx).total_memory / 1e9
            except Exception:
                vram_gb = 8.0
            if vram_gb < 20.0 and config_model and config_model != device_model:
                print(f"[INFO] Config model '{config_model}' overridden to "
                      f"'{device_model}' for CUDA ({vram_gb:.1f} GB VRAM < 20 GB) compatibility")
                return device_model
        
        return config_model or device_model

    def _get_dtype(self):
        """Get appropriate dtype for the device."""
        if self.device.type == "cuda":
            if torch.cuda.is_bf16_supported(including_emulation=False):
                return torch.bfloat16
            return torch.float16
        return torch.float32

    def _get_safe_batch_params(self):
        """Get memory-safe batch size and group size for current device."""
        if self.config:
            batch_size = self.config.training.batch_size
            group_size = self.config.training.group_size
        else:
            batch_size = 2
            group_size = 2
        
        if self.device.type == "mps":
            group_size = min(max(2, group_size), _MPS_SAFE_LIMITS["max_group_size"])
            batch_size = max(group_size, min(batch_size, _MPS_SAFE_LIMITS["max_batch_size"]))
            if batch_size % group_size != 0:
                batch_size = group_size
        elif self.device.type == "cpu":
            group_size = 2
            batch_size = 2
        else:
            if batch_size < group_size:
                batch_size = group_size
            elif batch_size % group_size != 0:
                batch_size = (batch_size // group_size) * group_size
        
        return batch_size, group_size

    def _get_max_new_tokens(self):
        """Get generation length, capped for memory-constrained devices."""
        tokens = self.config.generation.max_new_tokens if self.config else 256
        if self.device.type == "mps":
            tokens = min(tokens, _MPS_SAFE_LIMITS["max_new_tokens"])
        elif self.device.type == "cpu":
            tokens = min(tokens, 128)
        return tokens

    def load_model(self):
        """Load model and tokenizer, respecting device constraints and attention config."""
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        model_id = self._resolve_model_id()
        dtype = self._get_dtype()
        revision = self.config.model.revision if self.config and model_id == self.config.model.id else "main"
        
        print(f"[PaintGRPOTrainer] Loading model: {model_id}")
        print(f"[PaintGRPOTrainer] Device: {self.device} | Dtype: {dtype}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left", revision=revision)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        model_config = AutoConfig.from_pretrained(model_id, revision=revision)
        model_config.sliding_window = None
        model_config.use_sliding_window = False
        
        model_kwargs = {
            "config": model_config,
            "torch_dtype": dtype,
        }
        if self.device.type in ("cuda", "mps", "cpu"):
            model_kwargs["attn_implementation"] = "sdpa"
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision,
            **model_kwargs
        ).to(self.device)
        
        if hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()
        
        print(f"[PaintGRPOTrainer] Model loaded: {model_id} "
              f"({sum(p.numel() for p in self.model.parameters()) / 1e6:.0f}M params)")
        
        return self.model, self.tokenizer

    def build_reward_functions(self):
        """Score exactly what the model emitted after removing its code fence."""
        from paint_rl.config.core import ACTIVE_CONFIG
        from paint_rl.rewards.api import make_training_composer
        from paint_rl.rewards.validation import validate_reward_bundle

        if self.renderer is None:
            raise RuntimeError("Visual training requires the renderer")
        config = self.config or ACTIVE_CONFIG
        composer = make_training_composer(config)

        def visual_reward(prompts, completions, **kwargs):
            items = []
            for prompt, completion in zip(prompts, completions, strict=True):
                if isinstance(prompt, list):
                    prompt = next(m["content"] for m in reversed(prompt) if m["role"] == "user")
                prompt = prompt.removeprefix("Create generative art in p5.js: ").strip()
                items.append({"prompt": prompt, "code": extract_training_code(completion),
                              "seed": config.run.seed})
            results = self.renderer.render_batch(items, strict=True)
            scores = []
            for item, result in zip(items, results, strict=True):
                error = result.get("error_classification")
                if error in {"BROWSER_ERROR", "RENDERER_UNAVAILABLE", "BATCH_HTTP_ERROR",
                             "BATCH_RENDER_ERROR", "RENDERER_OVERLOAD", "BATCH_ERROR",
                             "RENDERER_HTTP_ERROR", "RENDERER_PROTOCOL_ERROR"}:
                    raise RuntimeError(f"Visual training interrupted: {error}")
                bundle = validate_reward_bundle(composer.compute(
                    render_result=result, image_path=result.get("image_path"),
                    prompt=item["prompt"], code=item["code"]))
                for component in bundle["components"]:
                    if (component.error_state or "").startswith(("PROMPT_ALIGN_ERROR", "AESTHETIC_ERROR")):
                        raise RuntimeError(component.error_state)
                scores.append(bundle["total"])
                writer = getattr(self, "_active_dashboard_writer", None)
                if writer and result.get("image_path") and int(os.environ.get("LOCAL_RANK", 0)) == 0:
                    writer.add_sample(prompt=item["prompt"], code=item["code"],
                                      image_path=result["image_path"], reward=bundle["total"],
                                      scorecard=composer.generate_scorecard(bundle),
                                      step=getattr(self, "_current_step", 0))
            return scores

        return [visual_reward]

    def load_dataset(self, split="train"):
        """Load prompts from versioned dataset files formatted as conversational ChatML messages."""
        from datasets import Dataset

        if split == "train":
            filename = "prompts_v1.jsonl"
        else:
            filename = f"{split}.jsonl"
        
        dataset_path = os.path.join(self._repo_root, "datasets", filename)
        records = []
        
        if os.path.exists(dataset_path):
            with open(dataset_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        prompt_text = data.get("prompt", data.get("text", ""))
                        if prompt_text:
                            records.append({
                                "prompt": [
                                    {"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": f"Create generative art in p5.js: {prompt_text}"}
                                ],
                                "prompt_id": data.get("prompt_id", ""),
                                "category": data.get("category", ""),
                                "difficulty": data.get("difficulty", "")
                            })
        
        if not records:
            print(f"[WARN] Dataset not found at {dataset_path}, using fallback prompts")
            records = [
                {
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": "Create generative art in p5.js: Paint a field of wildflowers with soft watercolor washes and organic brush textures"}
                    ],
                    "prompt_id": "fallback_001",
                    "category": "flower",
                    "difficulty": "easy"
                },
                {
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": "Create generative art in p5.js: A towering oak tree in autumn with leaves of gold and crimson"}
                    ],
                    "prompt_id": "fallback_002",
                    "category": "tree",
                    "difficulty": "medium"
                }
            ]
        
        return Dataset.from_list(records)

    def _clear_memory(self):
        """Aggressively free memory between phases. Critical for MPS."""
        import gc
        gc.collect()
        if self.device.type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()

    def train(self, max_steps=None, checkpoint_dir=None, dataset=None, callbacks=None, experiment_state=None):
        """Run actual GRPO training loop."""
        if not self.model or not self.tokenizer:
            self.load_model()
        
        if dataset is None:
            dataset = self.load_dataset()
        reward_funcs = self.build_reward_functions()
        
        from peft import LoraConfig, PeftModel
        from trl import GRPOTrainer, GRPOConfig

        peft_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        output_dir = checkpoint_dir or os.path.join(
            self._repo_root, "artifacts", "checkpoints", "grpo_run"
        )
        os.makedirs(output_dir, exist_ok=True)
        
        batch_size, num_gens = self._get_safe_batch_params()
        max_new_tokens = self._get_max_new_tokens()
        steps = max_steps or (self.config.training.max_steps if self.config else 100)
        lr = getattr(self.config.training, "learning_rate", 5e-6) if (self.config and hasattr(self.config, "training") and self.config.training) else 5e-6
        
        print(f"[PaintGRPOTrainer] Training with real GRPOTrainer:")
        print(f"  batch_size={batch_size}, num_generations={num_gens}")
        print(f"  max_steps={steps}, lr={lr}")
        print(f"  max_new_tokens={max_new_tokens}")
        print(f"  output_dir={output_dir}")
        
        prompt_batch_size = num_gens
        grad_accum = max(1, batch_size // num_gens)
        
        grpo_kwargs = {
            "output_dir": output_dir,
            "learning_rate": lr,
            "per_device_train_batch_size": prompt_batch_size,
            "gradient_accumulation_steps": grad_accum,
            "num_generations": num_gens,
            "max_completion_length": max_new_tokens,
            "max_steps": steps,
            "logging_steps": 1,
            "save_steps": steps,
            "save_strategy": "steps",
            "report_to": "none",
            "temperature": self.config.generation.temperature if self.config else 0.7,
            "lr_scheduler_type": "constant",
        }
        
        if self.device.type == "mps":
            grpo_kwargs["gradient_checkpointing"] = True
            grpo_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
            grpo_kwargs["fp16"] = False
            grpo_kwargs["bf16"] = False
        elif self.device.type == "cuda":
            grpo_kwargs["gradient_checkpointing"] = True
            grpo_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
            grpo_kwargs["fp16"] = not torch.cuda.is_bf16_supported(including_emulation=False)
            grpo_kwargs["bf16"] = torch.cuda.is_bf16_supported(including_emulation=False)
            grpo_kwargs["ddp_find_unused_parameters"] = False
        else:
            grpo_kwargs["gradient_checkpointing"] = False
            grpo_kwargs["fp16"] = False
            grpo_kwargs["bf16"] = False
            grpo_kwargs["use_cpu"] = True
        
        if callbacks:
            grpo_kwargs["temperature"] = self.compute_temperature(0)
            grpo_kwargs["save_strategy"] = "no"
        training_args = GRPOConfig(**grpo_kwargs)
        # A single-process Kaggle run reserves the second device for the image scorer.
        # TrainingArguments otherwise enables single-process DataParallel on both cards.
        if self.device.type == "cuda" and int(os.environ.get("WORLD_SIZE", "1")) == 1:
            _ = training_args.device
            training_args._n_gpu = 1

        self.trainer = GRPOTrainer(
            model=self.model,
            reward_funcs=reward_funcs,
            callbacks=callbacks,
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
            peft_config=None if isinstance(self.model, PeftModel) else peft_config,
        )
        
        train_result = self.trainer.train()
        
        is_main_process = True
        if hasattr(self.trainer, "accelerator"):
            is_main_process = self.trainer.accelerator.is_main_process
        elif "LOCAL_RANK" in os.environ:
            is_main_process = int(os.environ["LOCAL_RANK"]) == 0

        if is_main_process:
            final_dir = os.path.join(output_dir, "final_adapter")
            os.makedirs(final_dir, exist_ok=True)
            self.trainer.save_model(final_dir)
            print(f"[PaintGRPOTrainer] [OK] Model saved to {final_dir}")
            
            from hashlib import sha256
            from pathlib import Path
            from uuid import uuid4
            from paint_rl.config.core import CONFIG_HASH
            from paint_rl.trainer.checkpoint_validator import CheckpointValidator

            weights = Path(final_dir) / "adapter_model.safetensors"
            CheckpointValidator.validate_safetensors(weights)
            state = {
                "run_id": uuid4().hex,
                "config_hash": CONFIG_HASH,
                "base": self._resolve_model_id(),
                "base_revision": getattr(self.model.config, "_commit_hash", None),
                **(experiment_state or {}),
                "steps": self.trainer.state.global_step,
                "adapter_sha256": sha256(weights.read_bytes()).hexdigest(),
            }
            state_path = Path(final_dir) / "experiment_state.json"
            state_path.write_text(json.dumps(state, indent=2), encoding="utf8")
            CheckpointValidator.validate_experiment_state(state_path)

        self._clear_memory()
        return train_result

    def one_step_test(self):
        """Execute exactly 1 GRPO step for hardware validation."""
        checkpoint_dir = os.path.join(
            self._repo_root, "artifacts", "checkpoints", "step_1_test"
        )
        batch_size, _ = self._get_safe_batch_params()
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        raw_dataset = self.load_dataset("train")
        take_count = min(batch_size * max(1, world_size), len(raw_dataset))
        dataset = raw_dataset.select(range(take_count))
        return self.train(max_steps=1, checkpoint_dir=checkpoint_dir, dataset=dataset)

    @staticmethod
    def compute_temperature(step, t_max=0.85, t_min=0.55, tau=100):
        """Exponential temperature annealing schedule."""
        import math
        return t_min + (t_max - t_min) * math.exp(-step / tau)

    def train_cyclic(self, steps_per_cycle=25, max_steps=None, checkpoint_dir=None,
                     unattended=False, enable_dashboard=False, dashboard_path=None):
        """Pause for inspection between cycles while retaining a single optimizer and scheduler."""
        from transformers import TrainerCallback
        from paint_rl.telemetry.dashboard import DashboardWriter

        if steps_per_cycle <= 0 or (max_steps is not None and max_steps <= 0):
            raise ValueError("Step limits must be positive")
        owner = self
        metrics = []
        writer = None
        if enable_dashboard and int(os.environ.get("RANK", "0")) == 0:
            writer = DashboardWriter(dashboard_path or os.path.join(self._repo_root, "artifacts", "dashboard.html"))
        self._active_dashboard_writer = writer
        self._current_step = 0

        class CycleCallback(TrainerCallback):
            remaining = 1

            def __init__(self):
                self.logs = []

            def on_step_begin(self, args, state, control, **kwargs):
                owner._current_step = state.global_step

            def on_log(self, args, state, control, logs=None, **kwargs):
                if not logs or "loss" not in logs:
                    return
                self.logs.append(logs)
                step = state.global_step
                if step % steps_per_cycle and step != state.max_steps:
                    return
                def mean(key):
                    values = [row[key] for row in self.logs if key in row]
                    return sum(values) / len(values) if values else 0.0

                metric = {"cycle": len(metrics) + 1, "steps_done": step, "loss": mean("loss"),
                          "reward": mean("reward"), "grad_norm": mean("grad_norm"),
                          "entropy": mean("entropy"), "temperature": owner.trainer.generation_config.temperature}
                metrics.append(metric)
                self.logs.clear()
                if writer:
                    writer.update(metrics)
                if state.is_world_process_zero:
                    print(f"Cycle {len(metrics)}: step {step}, mean reward {metric['reward']:.3f}")
                owner.trainer.generation_config.temperature = owner.compute_temperature(step)
                if unattended or step >= state.max_steps:
                    return
                self.remaining -= 1
                if self.remaining:
                    return
                proceed = 1
                if state.is_world_process_zero:
                    try:
                        answer = input("Continue [y / n / cycle count]? ").strip().lower()
                    except (EOFError, KeyboardInterrupt):
                        answer = "n"
                    if answer in {"n", "no", "quit", "q", "exit"}:
                        proceed = 0
                    elif answer.isdigit():
                        proceed = max(1, int(answer))
                if torch.distributed.is_initialized():
                    choice = [proceed]
                    torch.distributed.broadcast_object_list(choice, src=0)
                    proceed = choice[0]
                self.remaining = proceed
                if not proceed:
                    control.should_training_stop = True

        result = self.train(max_steps=max_steps or sys.maxsize, checkpoint_dir=checkpoint_dir,
                            callbacks=[CycleCallback()])
        return {"total_steps": self.trainer.state.global_step, "total_cycles": len(metrics),
                "metrics": metrics, "final_loss": result.training_loss}
