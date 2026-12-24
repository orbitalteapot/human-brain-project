"""Inherited language: a brain whose reading, speech and workspace begin as a donor's.

huggingface.co is not reachable where these run, so the donor is a tiny Qwen3.5 built
from a ``transformers`` config with random weights (its norms and decays perturbed off
their initial values, so a mis-mapped weight cannot hide), saved as a real checkpoint
folder beside the brain's own BPE tokenizer. What these pin:

* Qwen3.5 is a hybrid (Gated DeltaNet + gated attention) and its blocks are held as
  they are: grafted speech with no prefix computes exactly the donor's next-token
  distribution in fp32, and a cached generation computes what a full pass does;
* each region takes the layers the plan names (reading the first, the workspace evenly
  spaced, speech all), the lexicon takes the donor's rows (by row selection through a
  ``sub:`` cut), and a donor that does not speak the vocabulary is refused;
* the weights round-trip, a sidecar rebuilds the brain without the donor's files, the
  trainer grafts a NEW brain only, and a grown brain and its old checkpoints are as
  they were;
* no parameter of a grafted brain is dead.
"""

from __future__ import annotations

import dataclasses
import json
import shutil

import pytest
import torch
from torch.utils.data import DataLoader

transformers = pytest.importorskip("transformers")
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig  # noqa: E402

from brain.brain import Brain  # noqa: E402
from brain.checkpoint import load_compatible  # noqa: E402
from brain.config import (  # noqa: E402
    PRESETS, Config, apply_preset, read_config_sidecar, write_config_sidecar,
)
from brain.core.tokenizer import BPETokenizer  # noqa: E402
from brain.data.tokenizer import _CACHE  # noqa: E402
from brain.nn import HybridStack  # noqa: E402
from brain.regions import donor  # noqa: E402

PROSE = ("the quick brown fox jumps over the lazy dog while the cat watches from the "
         "warm windowsill and the kettle starts to sing. ") * 200


def tiny_donor(vocab: int, tie: bool = True, seed: int = 0) -> Qwen3_5ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen3_5TextConfig(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=8, tie_word_embeddings=tie)
    model = Qwen3_5ForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name or "dt_bias" in name or "A_log" in name:
                parameter.add_(torch.randn_like(parameter) * 0.3)
    return model


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("donor")
    book = root / "book.txt"
    book.write_text(PROSE)
    tokenizer_path = root / "tokenizer.json"
    tokenizer = BPETokenizer.train([book], vocab_size=300, save_to=tokenizer_path)
    folders = {}
    for name, tie in (("tied", True), ("untied", False)):
        model = tiny_donor(tokenizer.vocab_size, tie=tie)
        folder = root / name
        model.save_pretrained(folder)
        shutil.copy(tokenizer_path, folder / "tokenizer.json")
        folders[name] = (folder, model)
    stranger = root / "stranger.txt"
    stranger.write_text("".join(chr(0x3041 + i % 80) for i in range(20000)))
    stranger_tok = root / "stranger.json"
    BPETokenizer.train([stranger], vocab_size=300, save_to=stranger_tok)
    yield {"tokenizer": tokenizer_path, "vocab": tokenizer.vocab_size, "folders": folders,
           "root": root, "stranger": stranger_tok, "book": book}
    _CACHE.clear()


def config(world, which: str = "tied", **changes) -> Config:
    folder = world["folders"][which][0]
    cfg = dataclasses.replace(
        Config(), tokenizer=f"bpe:{world['tokenizer']}", model_dim=64, transformer_heads=4,
        memory_dim=96, transformer_layers=4, frame_encoder_layers=1,
        temporal_encoder_layers=1, auditory_layers=1, text_encoder_layers=2,
        language_production_layers=1, narrative_layers=1, video_frames=2,
        num_object_slots=3, workspace_audio_tokens=4, workspace_text_tokens=4,
        workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32", sequence_length=2,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
        language_init=f"donor:{folder}")
    return donor.resolve(dataclasses.replace(cfg, **changes), log=lambda _: None)


def grafted(world, which: str = "tied", **changes):
    cfg = config(world, which, **changes)
    torch.manual_seed(1)
    brain = Brain(cfg).eval()
    donor.graft(brain, cfg, log=lambda _: None)
    return brain, cfg


# --------------------------------------------------------------- the donor
def test_qwen35_is_a_hybrid_and_its_blocks_are_held(world):
    folder = world["folders"]["tied"][0]
    arch = donor.architecture(donor.read_config(str(folder)))
    assert set(arch["layer_types"]) == {"linear_attention", "full_attention"}
    assert arch["layer_types"][3] == "full_attention"            # one in four
    assert arch["shape"]["rotary_dim"] == 4                      # a quarter of each head
    assert arch["tie"] is True
    brain, _ = grafted(world)
    assert isinstance(brain.language_production.blocks, HybridStack)
    assert brain.language_production.blocks.kinds == arch["layer_types"]


def test_a_donor_of_another_kind_is_refused():
    with pytest.raises(donor.DonorError, match="Qwen3.5 hybrid"):
        donor.architecture({"model_type": "llama", "hidden_size": 64,
                            "num_attention_heads": 4, "num_hidden_layers": 2,
                            "intermediate_size": 128})
    with pytest.raises(donor.DonorError, match="mixture-of-experts"):
        donor.architecture({"model_type": "qwen3_5_moe_text", "num_experts": 8,
                            "hidden_size": 64, "num_attention_heads": 4,
                            "num_hidden_layers": 2, "intermediate_size": 128})


@pytest.mark.parametrize("which", ["tied", "untied"])
def test_grafted_speech_with_no_prefix_is_the_donor(world, which):
    brain, _ = grafted(world, which)
    model = world["folders"][which][1]
    ids = torch.randint(0, world["vocab"], (2, 40), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        theirs = model(ids).logits.float()
        ours = brain.language_production.language_model(ids).float()
    assert torch.allclose(ours, theirs, atol=1e-5), (ours - theirs).abs().max()
    assert torch.allclose(ours.softmax(-1), theirs.softmax(-1), atol=1e-6)
    assert brain.language_production.tied is (which == "tied")


def test_a_multimodal_checkpoint_layout_grafts_the_same(world, tmp_path):
    """Qwen3.5 ships as Qwen3_5ForConditionalGeneration: the text model under
    ``model.language_model.``, a vision tower and a multi-token-prediction head beside
    it, and the text architecture under ``text_config``."""
    from safetensors.torch import save_file

    model = world["folders"]["tied"][1]
    folder = tmp_path / "vlm"
    folder.mkdir()
    tensors = {k.replace("model.", "model.language_model.", 1): v.detach().clone().contiguous()
               for k, v in model.state_dict().items() if k != "lm_head.weight"}
    tensors["model.visual.patch_embed.proj.weight"] = torch.zeros(4, 4)
    tensors["mtp.fc.weight"] = torch.zeros(4, 4)
    save_file(tensors, str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"],
        "tie_word_embeddings": True, "text_config": model.config.to_dict()}))
    shutil.copy(world["tokenizer"], folder / "tokenizer.json")
    brain, _ = grafted(world, language_init=f"donor:{folder}")
    ids = torch.randint(0, world["vocab"], (1, 20))
    with torch.no_grad():
        assert torch.allclose(brain.language_production.language_model(ids),
                              model(ids).logits, atol=1e-5)


def test_cached_generation_computes_what_a_full_pass_does(world):
    brain, _ = grafted(world)
    speech = brain.language_production
    embed = speech.embedding(torch.randint(0, world["vocab"], (1, 24)))
    with torch.no_grad():
        full, _ = speech.blocks.run(embed)
        first, caches = speech.blocks.run(embed[:, :9], want_cache=True)
        pieces = [first]
        for t in range(9, 24):
            out, caches = speech.blocks.run(embed[:, t:t + 1], caches=caches, offset=t)
            pieces.append(out)
    assert torch.allclose(torch.cat(pieces, dim=1), full, atol=1e-5)
    state = torch.randn(1, brain.cfg.model_dim)
    out = speech.generate(state, max_len=6, greedy=True)          # the inherited contract
    assert out.shape[0] == 1 and out.shape[1] <= 6


def test_each_region_takes_the_layers_its_plan_names(world):
    brain, cfg = grafted(world)
    plan = donor.plan(cfg)
    assert plan.reading == [0, 1] and plan.workspace == [0, 2, 3, 5]
    model = world["folders"]["tied"][1]
    theirs = model.model.layers
    speech = brain.language_production.blocks.layers
    reading = brain.language_cortex.transformer.layers
    workspace = brain.prefrontal_cortex.workspace.layers
    assert [b.kind for b in workspace] == [plan.layer_types[i] for i in plan.workspace]
    assert "full_attention" in [b.kind for b in workspace]
    for ours, index in [(speech[i], i) for i in range(6)] + list(zip(reading, plan.reading)) \
            + list(zip(workspace, plan.workspace)):
        assert torch.equal(ours.ffn.down_proj.weight, theirs[index].mlp.down_proj.weight)
        assert torch.equal(ours.attention_norm.weight, theirs[index].input_layernorm.weight)
    # one lexicon: reading reads through the rows speech writes with
    assert brain.language_cortex.embedding is brain.language_production.embedding
    assert torch.equal(brain.language_production.embedding.weight,
                       model.model.embed_tokens.weight)
    # the brain's own entries into the donor's stream start at the donor's scale
    scale = model.model.embed_tokens.weight.pow(2).mean(-1).sqrt().mean()
    assert torch.allclose(brain.prefrontal_cortex.workspace.entry.weight,
                          torch.full_like(brain.prefrontal_cortex.workspace.entry.weight, float(scale)))


def test_a_cut_vocabulary_takes_its_rows_by_selection(world, tmp_path):
    import numpy as np
    from brain.data.subvocab import SubVocabulary, always_kept, fingerprint, select_kept

    _CACHE.clear()
    full = BPETokenizer.load(world["tokenizer"])
    counts = np.zeros(full.vocab_size, dtype=np.int64)
    np.add.at(counts, full.encode(PROSE[:2000]), 1)
    always = always_kept(full)
    kept = select_kept(counts, 1, always["bytes"] + always["special"])
    cut = SubVocabulary(f"bpe:{world['tokenizer']}", full.vocab_size, kept, counts[kept],
                        fingerprint(full, kept))
    path = cut.save(tmp_path / "vocabulary.json")
    brain, cfg = grafted(world, tokenizer=f"sub:{path}")
    table = brain.language_production.embedding.weight
    assert table.shape[0] == len(kept) < full.vocab_size
    donor_table = world["folders"]["tied"][1].model.embed_tokens.weight
    assert torch.equal(table, donor_table[torch.tensor(cut.kept)])
    _CACHE.clear()


def test_a_donor_that_does_not_speak_the_vocabulary_is_refused(world, tmp_path):
    folder = tmp_path / "stranger-donor"
    shutil.copytree(world["folders"]["tied"][0], folder)
    shutil.copy(world["stranger"], folder / "tokenizer.json")
    cfg = config(world, language_init=f"donor:{folder}")
    brain = Brain(cfg)
    with pytest.raises(donor.DonorError, match="does not speak"):
        donor.graft(brain, cfg, log=lambda _: None)


def test_a_brain_that_reads_bytes_cannot_inherit(world):
    cfg = config(world, tokenizer="byte")
    with pytest.raises(donor.DonorError, match="bytes"):
        donor.graft(Brain(cfg), cfg, log=lambda _: None)


def test_the_width_follows_the_donor(world):
    cfg = dataclasses.replace(config(world), model_dim=96, donor_shape="")
    with pytest.raises(donor.DonorError, match="model_dim must be 64"):
        Brain(cfg)
    assert donor.resolve(cfg, log=lambda _: None).model_dim == 64


# ------------------------------------------------------------- living with it
def test_weights_round_trip_and_the_sidecar_rebuilds_without_the_donor(world, tmp_path):
    brain, cfg = grafted(world)
    path = tmp_path / "brain.pt"
    torch.save({"model": brain.state_dict()}, path)
    write_config_sidecar(cfg, path)

    stored = read_config_sidecar(path)
    assert stored.language_init == cfg.language_init and json.loads(stored.donor_shape)
    moved = tmp_path / "away"
    folder = world["folders"]["tied"][0]
    shutil.move(str(folder), str(moved))           # the donor's files are gone
    try:
        fresh = Brain(stored).eval()
        loaded, skipped, missing = load_compatible(fresh, torch.load(path)["model"])
    finally:
        shutil.move(str(moved), str(folder))
    assert not skipped and not missing
    for (name, ours), (_, theirs) in zip(brain.state_dict().items(), fresh.state_dict().items()):
        assert torch.equal(ours, theirs), name


def test_the_trainer_grafts_a_new_brain_and_its_target(world, capsys):
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    cfg = config(world)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(cfg))
    trainer.begin_life()
    assert "inherited from" in capsys.readouterr().out
    model = world["folders"]["tied"][1]
    ids = torch.randint(0, world["vocab"], (1, 12))
    with torch.no_grad():
        assert torch.allclose(trainer.model.language_production.language_model(ids),
                              model(ids).logits, atol=1e-5)
    for name in ("language_cortex", "prefrontal_cortex"):
        ours = getattr(trainer.model, name).state_dict()
        for key, value in trainer.target[name].state_dict().items():
            assert torch.equal(value, ours[key]), (name, key)


def test_a_grown_brain_and_its_checkpoints_are_as_they_were(world):
    cfg = dataclasses.replace(config(world), language_init="", donor_shape="",
                              tokenizer="byte")
    torch.manual_seed(0)
    brain = Brain(cfg)
    assert not any(isinstance(m, HybridStack) for m in brain.modules())
    old = {k: v.clone() for k, v in brain.state_dict().items()}
    torch.manual_seed(0)
    again = Brain(cfg)
    loaded, skipped, missing = load_compatible(again, old)
    assert not skipped and not missing


def test_language_init_is_for_a_new_life_only(world, tmp_path):
    from brain.cli import load_config

    path = tmp_path / "brain.pt"
    path.write_bytes(b"a lived brain")
    grown = dataclasses.replace(config(world), language_init="", donor_shape="")
    write_config_sidecar(grown, path)
    with pytest.raises(SystemExit, match="new run only"):
        load_config(path, [f"language_init={config(world).language_init}"])


def test_the_spark_donor_preset(world):
    preset = PRESETS["spark-donor"]["config"]
    # The plain (base) donor: no assistant's habit of agreeing (docs/friendship.md).
    assert preset["language_init"] == "donor:Qwen/Qwen3.5-2B-Base" and preset["model_dim"] == 2048
    assert PRESETS["spark-donor-chat"]["config"]["language_init"] == "donor:Qwen/Qwen3.5-2B"
    cfg = apply_preset(Config(), "spark-donor")
    assert cfg.senses == "pretrained" and cfg.transformer_layers == 16
    # 16 of a 24-layer donor's layers, evenly spaced, first and last kept, the 3:1 kept
    picked = donor.evenly_spaced(24, 16)
    assert picked[0] == 0 and picked[-1] == 23 and len(set(picked)) == 16
    kinds = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in picked]
    assert kinds.count("full_attention") == 4
    from brain.teachers import choose_teacher

    assert choose_teacher("spark-donor").name.startswith("remote:")   # nothing external on it


def test_no_parameter_is_dead_in_a_grafted_brain(world, video_file, text_dir, speech_dir):
    from brain.curriculum import Curriculum
    from brain.data import MediaWindowDataset, SpeechCorpusDataset, TextCorpusDataset
    from brain.training import LifespanTrainer

    cfg = config(world, sequence_length=3)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50,
                              curriculum=Curriculum(cfg))
    trainer.begin_life()
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    loaders = {
        "media": DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=3), batch_size=2),
        "text": DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2), batch_size=2),
        "speech": DataLoader(SpeechCorpusDataset(speech_dir, cfg), batch_size=2,
                             collate_fn=SpeechCorpusDataset.collate),
    }
    model = trainer.model
    reached = {name: False for name, p in model.named_parameters() if p.requires_grad}
    for _ in range(3):
        for source, loader in loaders.items():
            model.zero_grad(set_to_none=True)
            trainer.step(source, next(iter(loader)))
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                    reached[name] = True
    dead = sorted(name for name, seen in reached.items() if not seen)
    assert not dead, dead[:20]
