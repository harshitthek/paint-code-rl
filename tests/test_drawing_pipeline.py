import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw

from paint_rl.config.core import ACTIVE_CONFIG, CONFIG_HASH
from paint_rl.data.studies import drawing_studies
from paint_rl.rewards.api import make_training_composer
from paint_rl.trainer.drawing_study import supervised_tokens, train_studies
from paint_rl.utils.code_extractor import extract_training_code


def test_comparison_keeps_failed_attempts_separate_from_unfamiliar_prompts(tmp_path):
    from paint_rl.trainer.drawing_study import write_comparison

    good = dict(
        id="sails-teal-3",
        seed=0,
        prompt="boats",
        image="boats.png",
        code="draw()",
        success=True,
        visible=True,
        hit_token_limit=False,
    )
    failed = dict(
        id="transfer-sky",
        seed=0,
        prompt="moons",
        code="",
        raw="<script>bad</script>",
        success=False,
        visible=False,
        hit_token_limit=True,
        error="PARSE_ERROR",
    )
    result = write_comparison(tmp_path, {"base": [good, failed], "sft": [good, failed]})
    assert result["base"]["samples"] == 2
    assert result["base"]["recombination"]["visible"] == 1
    assert result["base"]["transfer"] == dict(samples=1, visible=0, success=0, hit_token_limit=1)
    page = (tmp_path / "comparison.html").read_text(encoding="utf8")
    assert "PARSE_ERROR" in page and "&lt;script&gt;" in page and "<script>" not in page
    with pytest.raises(ValueError, match="Mismatched"):
        write_comparison(tmp_path, {"base": [good], "sft": [dict(good, prompt="trees")]})


def test_studies_have_disjoint_targets_and_validation_per_family():
    rows = list(drawing_studies())
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]
    assert len({r["code"] for r in rows}) == 72
    assert len(train) == 66
    assert {r["family"] for r in train} == {r["family"] for r in val}
    assert {r["prompt"] for r in train}.isdisjoint(r["prompt"] for r in val)


def test_resume_restores_failures_and_requires_matching_samples(tmp_path):
    from paint_rl.trainer.drawing_study import restore_attempts

    src, dest = tmp_path / "src", tmp_path / "dest"
    src.mkdir()
    dest.mkdir()
    p = dict(id="one", prompt="a heron")
    rows = [
        dict(**p, seed=17, success=False),
        dict(**p, seed=53, success=True, image="sample-001.png"),
    ]
    manifest = src / "samples.jsonl"
    manifest.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    (src / "sample-001.png").write_bytes(b"picture")
    assert restore_attempts(src, dest, [p], [17, 53], complete=True) == rows
    assert (dest / "sample-001.png").read_bytes() == b"picture"
    for prompts, seeds in [([p], [53, 17]), ([dict(p, prompt="sails")], [17, 53]), ([], [])]:
        with pytest.raises(ValueError, match="expected prompts"):
            restore_attempts(src, dest, prompts, seeds)
    with pytest.raises(ValueError, match="instructions"):
        restore_attempts(src, dest, [p], [17, 53], guided=True)
    manifest.write_text(json.dumps(rows[0]) + "\n")
    assert restore_attempts(src, dest, [p], [17, 53]) == rows[:1]
    with pytest.raises(ValueError, match="expected prompts"):
        restore_attempts(src, dest, [p], [17, 53], complete=True)


def test_strict_extraction_preserves_syntax_and_refuses_truncated_fence():
    assert (
        extract_training_code([{"content": "```js\nfunction setup(){\n```"}]) == "function setup(){"
    )
    for text in [None, "", "```javascript\nfunction setup(){"]:
        assert extract_training_code(text) == ""


def test_authored_mode_selects_the_exact_verified_study():
    from paint_rl.data.studies import select_study

    identifier = "sails-indigo-4"
    assert select_study(identifier) == next(r for r in drawing_studies() if r["id"] == identifier)
    for invalid in (None, "", "sails-teal-0", "../sails-teal-3"):
        with pytest.raises(ValueError, match="Unknown drawing study"):
            select_study(invalid)


@pytest.mark.parametrize(
    "code", [None, "", "  ", extract_training_code("```js\nfunction setup(){")]
)
def test_missing_sketch_is_a_sample_failure(monkeypatch, code):
    from paint_rl.renderer.manager import RendererService

    service = RendererService()
    monkeypatch.setattr(service, "ensure_started", lambda: pytest.fail("Empty sketch went to HTTP"))
    result = service.render(code, strict=True)
    assert result["success"] is False
    assert result["error_classification"] == "PARSE_ERROR"


@pytest.mark.parametrize("ack", [None, False, True])
def test_strict_requests_require_confirmation_from_server(monkeypatch, ack):
    from paint_rl.renderer.manager import RendererService

    service = RendererService()
    monkeypatch.setattr(service, "ensure_started", lambda: True)

    def post(url, json, timeout):
        assert json["strict"] is True
        data = {"success": True}
        if "items" in json:
            data["results"] = [{"success": True, "batch_index": 0}]
        if ack is not None:
            data["strict"] = ack
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: data)

    monkeypatch.setattr(service._session, "post", post)
    single = service.render("function setup(){}", strict=True)
    (batch,) = service.render_batch([{"code": "function setup(){}"}], strict=True)
    for result in (single, batch):
        assert result["success"] is (ack is True)
        if ack is not True:
            assert result["error_classification"] == "RENDERER_PROTOCOL_ERROR"


def test_visual_reward_needs_render_marks_and_alignment(tmp_path):
    scorer = SimpleNamespace(score=lambda *a: 1.0, score_prompt_alignment=lambda *a: 0.7)
    composer = make_training_composer(ACTIVE_CONFIG, scorer)
    code = next(drawing_studies())["code"]
    png = tmp_path / "fixture.png"
    im = Image.new("RGB", (100, 100), "white")
    im.save(png)

    def score(ok=True):
        return composer.compute(
            {"success": ok, "error_classification": "RUNTIME_ERROR"},
            image_path=png,
            code=code,
            prompt="a red flower",
        )["total"]

    assert score() == 0
    ImageDraw.Draw(im).ellipse((15, 18, 81, 75), fill="red")
    im.save(png)
    assert score() > 0
    assert score(False) == 0
    scorer.score_prompt_alignment = lambda *a: 0.0
    assert score() == 0


def test_clip_rejects_missing_prompts_and_nonfinite_scores():
    from paint_rl.rewards.aesthetic import CLIPAestheticScorer

    scorer = object.__new__(CLIPAestheticScorer)
    scorer._device = "cpu"
    scorer._mlp = None
    scorer._processor = lambda **kw: SimpleNamespace(to=lambda device: {})
    scorer._model = SimpleNamespace(get_text_features=lambda: torch.ones((2, 1)))
    scorer._get_image_features = lambda path: torch.tensor([[float("nan")]])
    for prompt in (None, "", " "):
        with pytest.raises(ValueError, match="nonempty"):
            scorer.score_prompt_alignment("fixture", prompt)
    with pytest.raises(RuntimeError, match="Nonfinite"):
        scorer.score_prompt_alignment("fixture", "a bird")
    with pytest.raises(RuntimeError, match="Nonfinite"):
        scorer.score("fixture")


def test_cpu_supervised_step_updates_and_reloads_adapter(tmp_path):
    from paint_rl.trainer.drawing_study import load_study_adapter
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    raw = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "paint": 3}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    tokenizer.chat_template = "{% for m in messages %}{{ m.content }} [EOS] {% endfor %}"
    cfg = ACTIVE_CONFIG.model_copy(deep=True)
    cfg.supervised.epochs = 1
    cfg.supervised.accumulation = 1
    cfg.supervised.lora_rank = 2
    base_cfg = Qwen2Config(
        vocab_size=4,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(base_cfg)
    policy = SimpleNamespace(
        config=cfg, model=model, tokenizer=tokenizer, device=torch.device("cpu")
    )
    row = {"id": "probe", "split": "train", "prompt": "paint", "code": "paint paint"}
    ids, labels = supervised_tokens(tokenizer, row, 2048)
    assert (labels == -100).any() and (labels == 3).sum() == 2
    with pytest.raises(ValueError, match="needs"):
        supervised_tokens(tokenizer, row, 1)
    directory = tmp_path / "adapter"
    state = train_studies(
        policy,
        [row],
        directory,
        {
            "config_hash": CONFIG_HASH,
            "run_id": "cpu-probe",
            "base": "tiny",
            "base_revision": "fixture",
        },
    )
    assert state["steps"] == 1
    assert json.loads((directory / "experiment_state.json").read_text()) == state
    policy.model = Qwen2ForCausalLM(base_cfg)
    policy._resolve_model_id = lambda: "tiny"
    policy.model.config._commit_hash = "wrong"
    with pytest.raises(ValueError, match="revision"):
        load_study_adapter(policy, directory)
    policy.model.config._commit_hash = "fixture"
    assert load_study_adapter(policy, directory) == state
    assert any(
        p.detach().count_nonzero() for n, p in policy.model.named_parameters() if "lora_B" in n
    )
    (directory / "experiment_state.json").write_text(json.dumps({**state, "adapter_sha256": ""}))
    with pytest.raises(ValueError, match="checksum"):
        load_study_adapter(policy, directory)


def test_cyclic_training_keeps_one_trainer_across_reporting_boundaries(monkeypatch):
    from paint_rl.trainer.grpo import PaintGRPOTrainer

    policy = PaintGRPOTrainer(config=ACTIVE_CONFIG)
    starts = []

    def train(**args):
        starts.append(args["max_steps"])
        policy.trainer = SimpleNamespace(
            state=SimpleNamespace(global_step=0),
            generation_config=SimpleNamespace(temperature=0.85),
        )
        (callback,) = args["callbacks"]
        state = SimpleNamespace(global_step=0, max_steps=3, is_world_process_zero=True)
        for step in range(1, 4):
            state.global_step = step
            callback.on_log(None, state, SimpleNamespace(), logs={"loss": step, "reward": step / 3})
        policy.trainer.state.global_step = 3
        return SimpleNamespace(training_loss=2)

    monkeypatch.setattr(policy, "train", train)
    result = policy.train_cyclic(steps_per_cycle=2, max_steps=3, unattended=True)
    assert starts == [3]
    assert [m["steps_done"] for m in result["metrics"]] == [2, 3]
    assert result["metrics"][1]["temperature"] < result["metrics"][0]["temperature"]
