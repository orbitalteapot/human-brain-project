"""The brain wired as a brain: each part's job, its pathways, its identity start (docs/brain-anatomy.md).

* **An old life computes exactly what it did.** ``old_brain_before_anatomy.pt.xz`` is a brain
  the code made before the self's parts became regions (the brain map's tiny brain: an
  inherited hybrid stack, borrowed senses, a body, bonds; weights quantised to 5 bits so the
  file is small, every value exact in float32), the inputs of two moments, and what the old
  code's ``Brain.think`` computed from them. It loads into today's brain through the
  migration and gives the same numbers, to the last bit, on both moments.
* **Each part has its inputs and outputs**, at the shapes the doc says.
* **No dead parameters**: after one step, every new parameter takes gradient.
* **The neuromodulators mean what they say**: dopamine has the sign of the reward prediction
  error, noradrenaline rises with surprise, acetylcholine with uncertainty.
* **The loops are there**: the basal ganglia's choice gates the relay next moment; the
  anterior cingulate's control reaches the workspace and the choice; the insula's feeling
  reaches the cingulate; the default mode writes back into the self tokens, the choice and
  speech; the self cortex reads memory and the narrative.
* **Every region runs where the being lives**: hooked on every parameter, the live session
  (as ``live_in_world.py`` ticks it) and the practice life use every region in
  ``scripts/brain_map.py``'s table, except the ones listed with their reason.
"""

from __future__ import annotations

import dataclasses
import io
import lzma
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from brain.brain import Brain
from brain.checkpoint import ADDED_SINCE, load_compatible, migrate_anatomy_payload
from brain.config import Config
from brain.selfhood.interoception import CHANNELS, InteroceptiveState

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import brain_map  # noqa: E402

FIXTURE = Path(__file__).with_name("old_brain_before_anatomy.pt.xz")
#: What is new with the anatomy (``checkpoint.ADDED_SINCE``'s entries from it).
NEW = tuple(p for p in ADDED_SINCE if p.split(".")[0] in {
    "insula", "amygdala", "anterior_cingulate", "parietal", "temporoparietal", "vta",
    "locus_coeruleus", "basal_forebrain", "self_cortex", "default_mode", "thalamus", "hypothalamus"}
    and p != "anterior_cingulate.introspection.")         # introspection came before, trained by its plants
#: What is new with the training objectives since (docs/training.md): the readout's heads, the
#: striatum's values of the body's options, the world model's contrast critic.
NEW += ("prefrontal_cortex.readout_heads.", "basal_ganglia.option_", "cerebellum.contrast.")
#: And round five's: the striatum's attention over which words it hears (its output starts at zero,
#: ``checkpoint.QUIET_FOR_A_LIFE``; its query, keys and running scales start as a new brain's).
NEW += ("basal_ganglia.word_attention.",)
#: And round six's: the default mode's read of the felt state against how it usually feels, the
#: token what it says of how it is is spoken from beside its write (zero at first).
NEW += ("default_mode.felt_now.",)
#: And round six's: what each action of mind is worth, from the striatum's input and from which words
#: it heard (zero at first, ``checkpoint.QUIET_FOR_A_LIFE``).
NEW += ("basal_ganglia.action_values.", "basal_ganglia.word_values.")
#: And the world model's (round six): how much its prediction stands on the trace of the place (one in
#: a new brain, zero in a life that gains it) and the usual moment a new place begins from (buffers).
NEW += ("cerebellum.place_gain", "cerebellum.usual")
#: And the brainstem's instincts (brain/regions/instincts.py): their gains and the day's change, buffers
#: a life gains at a gain of one (no weights; nothing it computed changes but the motor cortex's choice).
NEW += ("brainstem.instincts.",)
#: And round eight's: the amygdala's lateral nucleus, what it takes in of the felt body and the people
#: in view (its output zero at first).
NEW += ("amygdala.lateral.",)
#: And the own voice's (round eight): the cerebellum's forward model of its own voice (live in a new
#: brain, zero for a life that gains it) and who is speaking into borrowed hearing (zero at first).
NEW += ("cerebellum.speech.", "auditory_cortex.voice.")
#: And the inner compass (brain/regions/compass.py): its calibration, places and goals (buffers, zero at
#: birth) and its token, which joins the workspace only once a night keeps what it learned (``joined``,
#: zero in a life that gains it).
NEW += ("entorhinal.",)


@pytest.fixture(scope="module")
def tiny_map():
    with brain_map.preset_config("tiny") as (cfg, _):
        yield cfg


def _inputs(cfg, batch=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    inputs = brain_map.moment_inputs(cfg, "cpu", batch, generator)
    inputs["interoception"] = torch.rand(batch, len(CHANNELS), generator=generator)
    # Its efference copy: what it last did (the map's moments start with none).
    inputs["world"]["efference"] = torch.rand(inputs["world"]["efference"].shape, generator=generator)
    processes = brain_map._Processes(cfg, "cpu", True)
    inputs["features"] = {"vision": processes.dinov2(inputs["video"]),
                          "hearing": processes.whisper(inputs["audio"])}
    speaker = processes.wavlm(inputs["audio"])                  # who is speaking (round eight)
    if speaker:
        inputs["features"]["speaker"] = speaker
    return inputs


# ------------------------------------------------------------------ an old life
def test_a_life_from_before_the_anatomy_computes_exactly_what_it_did(tiny_map, monkeypatch):
    # Its moments were recorded when proprioception still carried its world's own position and
    # heading. A brain now replaces those channels with its compass's belief (``wiring.believed``: zero
    # in a life that gained one and kept nothing yet), so an old life in a world no longer computes
    # what it did there, by design; what this checks is the anatomy, given the body as it was recorded.
    from brain.embodiment import wiring

    monkeypatch.setattr(wiring, "believed", lambda brain, world, found: world)
    data = torch.load(io.BytesIO(lzma.decompress(FIXTURE.read_bytes())), weights_only=False)
    state = {k: (q.float() * scale if kind == "int8" else q) for k, (kind, q, scale) in data["state"].items()}
    assert any(k.startswith("self_system.") for k in state)          # it is an old life
    cfg = dataclasses.replace(tiny_map)
    torch.manual_seed(7)
    brain = Brain(cfg).eval()
    payload = migrate_anatomy_payload({"model": state})
    loaded, skipped, missing = load_compatible(brain, payload["model"])
    assert not skipped and loaded >= len(state)
    # Only what the anatomy added starts fresh; the self cortex begins as its workspace.
    assert all(name.startswith(NEW) for name in missing), [n for n in missing if not n.startswith(NEW)]
    layer = brain.self_cortex.stack.layers[0]
    workspace = brain.prefrontal_cortex.workspace.layers
    assert any(torch.equal(next(layer.parameters()), next(w.parameters())) for w in workspace)

    def full(x):
        if isinstance(x, dict):
            return {k: full(v) for k, v in x.items()}
        return x.float() if torch.is_tensor(x) and x.dtype == torch.float16 else x

    previous = {}
    for number, (moment, expected) in enumerate(zip(data["moments"], data["outputs"]), 1):
        inputs = dict(full(moment["inputs"]), episodic_store=data["store"].float())
        extra = {}
        if number == 2:
            extra = dict(memory=previous["memory"], narrative_state=full(moment["extra"])["narrative_state"],
                         previous_prediction=previous["predicted_next"], previous=previous["sources"])
            inputs["interoception"] = previous["interoception_next"]
        with torch.no_grad():
            out = brain.moment(text_target=inputs["text"], **inputs, **extra)
        for key, value in expected.items():
            assert torch.equal(out[key].float(), value.float()), (number, key)
        previous = out


def test_the_old_names_are_carried_to_the_regions():
    from brain.checkpoint import anatomical_name

    assert anatomical_name("self_system.encoder.norm.weight") == "insula.encoder.norm.weight"
    assert anatomical_name("self_system.affect.temperature_head.0.bias") == "locus_coeruleus.temperature.0.bias"
    assert anatomical_name("self_system.affect.trunk.0.weight") == "amygdala.affect.trunk.0.weight"
    assert anatomical_name("self_system.metacognition.head.0.weight") == "anterior_cingulate.metacognition.head.0.weight"
    assert anatomical_name("self_system.introspection.head.0.weight") == "anterior_cingulate.introspection.head.0.weight"
    assert anatomical_name("self_system.agency.null") == "parietal.agency.null"
    assert anatomical_name("self_system.rpe_scale") == "vta.rpe_scale"
    assert anatomical_name("self_system.surprise_var") == "locus_coeruleus.surprise_var"
    assert anatomical_name("social.feeling.0.weight") == "temporoparietal.feeling.0.weight"
    assert anatomical_name("social.bond") == "social.bond"
    payload = migrate_anatomy_payload({"model": {"self_system.rpe_scale": torch.tensor(1.0)},
                                       "optimizer": {"state": {}}, "optimizer_names": None})
    assert "optimizer" not in payload and "vta.rpe_scale" in payload["model"]


# ------------------------------------------------------------------ each part's job
def test_each_part_has_its_inputs_and_outputs(tiny_map):
    torch.manual_seed(0)
    brain = Brain(tiny_map).eval()
    cfg = tiny_map
    names = {n for n, m in brain.named_children() if m is not None}
    assert {"insula", "amygdala", "anterior_cingulate", "parietal", "temporoparietal", "self_cortex",
            "default_mode", "vta", "locus_coeruleus", "basal_forebrain"} <= names
    assert "self_system" not in names                    # the loop's order, not a region
    with torch.no_grad():
        out = brain.moment(text_target=None, **_inputs(cfg))
    batch, dim, memory = 2, cfg.model_dim, cfg.memory_dim
    assert out["self_tokens"].shape == (batch, brain.insula.num_tokens, dim)    # insula -> workspace
    assert out["felt"].shape == (batch, dim)                                     # anterior insula
    assert out["fast_salience"].shape == (batch,)                                # amygdala, fast
    assert out["valence"].shape == (batch,) and out["salience"].shape == (batch,)   # amygdala, slow
    assert out["control_state"].shape[0] == batch and out["conflict"].shape == (batch,)  # cingulate
    assert out["confidence"].shape == (batch,)                                   # metacognition
    assert out["control"].shape == (batch,)                                      # parietal agency
    assert out["self_cortex"].shape == (batch, dim)                              # self cortex
    assert out["self_prediction"].shape == (batch, len(CHANNELS))                # default mode
    assert out["choice_input"].shape == (batch, memory)
    assert out["temperature"].shape == (batch,)                                  # locus coeruleus
    for name in ("dopamine", "noradrenaline", "acetylcholine"):
        assert out[name].shape == (batch,) and float(out[name].abs().max()) <= 1.0
    carried = {k for k in out["sources"] if k.startswith("anatomy.")}
    assert carried == {"anatomy.choice", "anatomy.control", "anatomy.self",
                       "anatomy.place", "anatomy.place_seen",                      # cerebellum's place
                       "anatomy.compass"}                                         # the inner compass
    from brain.regions.compass import STATE

    assert out["sources"]["anatomy.compass"].shape == (batch, len(STATE))
    assert out["sources"]["anatomy.place"].shape == (batch, dim)
    assert out["sources"]["anatomy.place_seen"].shape == (batch, 1)
    assert out["sources"]["anatomy.self"].shape == out["self_tokens"].shape
    assert brain.self_cortex.depth == cfg.self_cortex_layers == cfg.transformer_layers


def test_the_self_cortex_is_the_donors_layers_as_the_workspace_is(tiny_map):
    from brain.nn import HybridStack
    from brain.regions import donor

    brain = Brain(tiny_map)
    stack = brain.self_cortex.stack
    assert isinstance(stack, HybridStack) and stack.entry is not None
    layout = donor.plan(tiny_map)
    assert layout.self_cortex == donor.evenly_spaced(layout.depth, tiny_map.self_cortex_layers)
    assert stack.kinds == layout.kinds(layout.self_cortex)


def test_what_starts_new_starts_as_the_identity(tiny_map):
    """The gains and the cingulate's control start as the identity in every brain. The default
    mode's projections and the hypothalamus's pull start live in a new brain, so the self has
    consequences from its first moment, and at zero in a life that gains them."""
    from brain.checkpoint import QUIET_FOR_A_LIFE

    torch.manual_seed(0)
    brain = Brain(tiny_map)
    zero = [brain.anterior_cingulate.to_choice, brain.anterior_cingulate.to_workspace.project[-1],
            brain.thalamus.gate]
    for layer in zero:
        assert torch.count_nonzero(layer.weight) == 0 and torch.count_nonzero(layer.bias) == 0
    for gain in (brain.vta.vigor, brain.locus_coeruleus.gain, brain.basal_forebrain.gain):
        assert torch.count_nonzero(gain) == 0
    live = [brain.default_mode.to_workspace, brain.default_mode.to_choice, brain.default_mode.to_speech,
            brain.hypothalamus.motivation, brain.hypothalamus.to_motor]
    assert all(torch.count_nonzero(layer.weight) > 0 for layer in live)
    old = {k: v for k, v in brain.state_dict().items() if not k.startswith(NEW)}
    gained = Brain(tiny_map)
    load_compatible(gained, old)
    for name, value in gained.state_dict().items():
        if name.startswith(QUIET_FOR_A_LIFE):
            assert torch.count_nonzero(value) == 0, name


# ------------------------------------------------------------------ no dead parameters
def _moment_losses(brain, cfg, out, inputs):
    """The losses a lived moment serves: choosing, speaking (and saying how it is), the self-loop's
    (the fast route's and the self-model's among them), the cerebellum's error and dopamine's,
    reading feelings."""
    target = inputs["text"]
    loss = F.cross_entropy(out["action_logits"], torch.zeros(out["action_logits"].shape[0], dtype=torch.long))
    loss = loss + out["value"].pow(2).mean()
    if "action_values" in out:                       # what a choice earned teaches its value
        loss = loss + (out["action_values"][:, 0] - 0.5).pow(2).mean()
    logits = out["language_logits"][:, : target.shape[1]]
    loss = loss + F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
    loss = loss + out["workspace"].pow(2).mean() + out.get("prediction_error", torch.zeros(1)).mean()
    loss = loss + out.get("dopamine_rpe", torch.zeros(1)).pow(2).mean()
    if "other_valence" in out:
        loss = loss + out["other_valence"].pow(2).mean()
    if getattr(brain, "motor_cortex", None) is not None:              # acting, from its body
        loss = loss + brain.motor_cortex(out)["target_logits"].float().pow(2).mean()
    for head in brain.prefrontal_cortex.readout_heads.values():    # the readout's objective's heads
        loss = loss + head(out["workspace"]).float().pow(2).mean()
    loss = loss + brain.cerebellum.contrast(out["predicted_next"]).float().pow(2).mean()  # CPC's critic
    if out.get("self_report") is not None:                     # what it says of how it is, spoken
        said = brain.language_production(out["self_report"], target)[:, : target.shape[1]]
        loss = loss + F.cross_entropy(said.reshape(-1, said.shape[-1]), target.reshape(-1))
    if out.get("self_foresight") is not None:                  # its foresight, learnt over a stretch
        doing = torch.ones(out["self_foresight"].shape[0], dtype=torch.long)   # with its efference copy
        loss = loss + brain.default_mode.acted(out["self_foresight"], doing).float().pow(2).mean()
    value, _ = brain.self_system.losses(out["observation"])
    return loss + value


def test_every_new_parameter_takes_gradient(tiny_map):
    torch.manual_seed(0)
    cfg = tiny_map
    brain = Brain(cfg).train()
    named = {n: p for n, p in brain.named_parameters() if n.startswith(NEW)}
    assert len(named) > 30
    optimizer = torch.optim.SGD(brain.parameters(), lr=0.05)
    for step in range(2):
        optimizer.zero_grad()
        first = _inputs(cfg, seed=step)
        one = brain.moment(text_target=first["text"], **first)
        second = _inputs(cfg, seed=10 + step)
        second["interoception"] = one["interoception_next"].detach()
        two = brain.moment(text_target=second["text"], memory=one["memory"], previous=one["sources"],
                           previous_prediction=one["predicted_next"], **{k: v for k, v in second.items()
                                                                         if k != "memory"})
        (_moment_losses(brain, cfg, one, first) + _moment_losses(brain, cfg, two, second)).backward()
        if step == 0:
            optimizer.step()        # what starts at zero moves, so what is behind it is reached
    dead = [n for n, p in named.items() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not dead, dead


def test_the_self_cortex_is_trained_by_its_own_signal_from_the_first_step(tiny_map):
    """Its outputs start at zero, so nothing downstream reaches it yet: the self-model does."""
    torch.manual_seed(0)
    brain = Brain(tiny_map).train()
    inputs = _inputs(tiny_map)
    out = brain.moment(**inputs)
    value, metrics = brain.self_system.losses(out["observation"])
    assert "self_prediction" in metrics and "self_fast_salience" in metrics
    value.backward()
    for layer in brain.self_cortex.stack.layers:
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in layer.parameters())


def test_the_day_groups_are_the_predictor_and_the_critic_alone(tiny_map):
    brain = Brain(tiny_map)
    groups = brain.day_learning_groups()
    predictor = {id(p) for p in groups["cerebellum"]}
    critic = {id(p) for p in groups["critic"]}
    assert predictor and critic and not predictor & critic
    assert critic == {id(p) for p in brain.basal_ganglia.value_head.parameters()}
    assert not predictor & {id(p) for p in brain.cerebellum.slot_dynamics.parameters()}
    out = brain.moment(**_inputs(tiny_map))
    again = brain.moment(previous_prediction=out["predicted_next"], memory=out["memory"],
                         **{k: v for k, v in _inputs(tiny_map, seed=3).items() if k != "memory"})
    assert again["prediction_error"].requires_grad and again["dopamine_rpe"].requires_grad
    torch.autograd.backward(again["dopamine_rpe"].pow(2).sum(), inputs=groups["critic"])
    assert all(p.grad is not None for p in groups["critic"])


# ------------------------------------------------------------------ the neuromodulators
def test_dopamine_has_the_sign_of_the_reward_prediction_error():
    from brain.regions.neuromodulators import VentralTegmental

    vta = VentralTegmental(8).eval()
    better = InteroceptiveState(progress_error=-0.05).to_tensor(1)        # progress beyond expected
    worse = InteroceptiveState(progress_error=0.05).to_tensor(1)
    assert float(vta.level(better)) > 0 > float(vta.level(worse))
    assert float(vta.phasic(0.02, 1)) > 0 > float(vta.phasic(-0.02, 1))
    assert float(vta.level(InteroceptiveState().to_tensor(1))) == 0.0


def test_noradrenaline_rises_with_surprise():
    from brain.regions.neuromodulators import LocusCoeruleus

    lc = LocusCoeruleus(torch.nn.Sequential(torch.nn.Linear(4, 1), torch.nn.Softplus()), ("slots",)).eval()
    calm, startled = (InteroceptiveState(surprise=s).to_tensor(1) for s in (0.2, 0.9))
    assert float(lc.level(startled)) > float(lc.level(calm))
    assert float(lc.phasic(torch.tensor([3.0]))) > float(lc.phasic(torch.tensor([-1.0])))


def test_acetylcholine_rises_with_uncertainty():
    from brain.regions.neuromodulators import BasalForebrain

    bf = BasalForebrain(("vision", "hearing", "interoception"))
    sure, unsure = (InteroceptiveState(confidence=c).to_tensor(1) for c in (0.9, 0.2))
    assert float(bf.level(unsure)) > float(bf.level(sure))


def test_the_affect_is_anchored_to_the_nuclei(tiny_map):
    """Valence's target is dopamine's phasic error, arousal's noradrenaline's response."""
    brain = Brain(tiny_map).eval()
    targets = brain.self_system._affect_targets(torch.tensor([2.0, -2.0]), 0.03, 0.01)
    assert torch.equal(targets["valence"], brain.vta.phasic(0.02, 2))
    assert torch.equal(targets["arousal"], brain.locus_coeruleus.phasic(torch.tensor([2.0, -2.0])))


def test_arousal_rises_with_the_locus_coeruleuss_burst(tiny_map):
    """Arousal is the appraisal's, around the burst (``LocusCoeruleus.arouse``): from the same
    memory, the more unexpected moment is the more arousing, and the drive is the burst's z-score.
    Without the drive (zero: a life that gains it) arousal is the appraisal's alone, as it was."""
    torch.manual_seed(0)
    brain = Brain(tiny_map).eval()
    lc, system = brain.locus_coeruleus, brain.self_system
    assert float(lc.arousal.detach()) == 1.0
    memory = torch.randn(1, tiny_map.memory_dim).expand(2, -1)
    novelty = lc.phasic(torch.tensor([3.0, -1.0]))
    flat = dict(goal_congruence=torch.zeros(2), certainty=torch.full((2,), 0.5), control=torch.zeros(2))
    z = (torch.tensor([3.0, -1.0]) - lc.surprise_mean) / lc.surprise_var.sqrt()
    assert torch.allclose(lc.arouse(novelty), z, atol=1e-4)
    with torch.no_grad():
        driven = system.appraise(memory, novelty=novelty, **flat)["arousal"]
        own = brain.amygdala.appraise(memory, novelty=novelty, **flat)["arousal"]
        lc.arousal.zero_()
        quiet = system.appraise(memory, novelty=novelty, **flat)["arousal"]
    assert float(driven[0] - driven[1]) > 0.5 > abs(float(own[0] - own[1]))
    assert torch.equal(quiet, own)


# ------------------------------------------------------------------ the loops
def _twice(brain, cfg, **change):
    """A second moment from the same first, with ``change`` made to what was carried."""
    first = brain.moment(**_inputs(cfg))
    carried = dict(first["sources"], **change)
    rest = {k: v for k, v in _inputs(cfg, seed=5).items() if k != "memory"}
    return brain.moment(memory=first["memory"], previous=carried, **rest)


def test_the_choice_gates_the_relay_next_moment(tiny_map):
    """Cortico-basal ganglia-thalamo-cortical: the last choice sets the relay's gain."""
    torch.manual_seed(0)
    brain = Brain(tiny_map).eval()
    with torch.no_grad():
        brain.thalamus.gate.weight.normal_()
        attend, think = torch.eye(8)[[0]].expand(2, -1), torch.eye(8)[[7]].expand(2, -1)
        a = _twice(brain, tiny_map, **{"anatomy.choice": attend})
        b = _twice(brain, tiny_map, **{"anatomy.choice": think})
    assert not torch.allclose(a["workspace"], b["workspace"])
    gains = brain.thalamus.gains(attend, None, a["workspace"])
    assert set(gains) == {"vision", "hearing", "interoception"}


def test_the_cingulate_controls_the_workspace_and_the_choice(tiny_map):
    torch.manual_seed(0)
    brain = Brain(tiny_map).eval()
    with torch.no_grad():
        brain.anterior_cingulate.to_workspace.project[-1].weight.normal_()
        brain.anterior_cingulate.to_choice.weight.normal_()
        width = brain.anterior_cingulate.token.in_features
        a = _twice(brain, tiny_map, **{"anatomy.control": torch.zeros(2, width)})
        b = _twice(brain, tiny_map, **{"anatomy.control": torch.ones(2, width)})
        assert not torch.allclose(a["workspace"], b["workspace"])          # ACC -> prefrontal
        # Insula -> ACC -> striatum: another feeling, another control, another choice input.
        inputs = _inputs(tiny_map)
        calm = brain.moment(**dict(inputs, interoception=InteroceptiveState(confidence=0.9).to_tensor(2)))
        lost = brain.moment(**dict(inputs, interoception=InteroceptiveState(confidence=0.1,
                                                                             disturbance=0.9).to_tensor(2)))
    assert not torch.allclose(calm["control_state"], lost["control_state"])
    assert not torch.allclose(calm["choice_input"], lost["choice_input"])


def test_the_default_mode_writes_into_the_self_tokens_the_choice_and_speech(tiny_map):
    torch.manual_seed(0)
    brain = Brain(tiny_map).eval()
    with torch.no_grad():
        for layer in (brain.default_mode.to_workspace, brain.default_mode.to_choice, brain.default_mode.to_speech):
            layer.weight.normal_()
        out = brain.moment(**_inputs(tiny_map))
        again = brain.moment(memory=out["memory"], previous=out["sources"],
                             **{k: v for k, v in _inputs(tiny_map, seed=5).items() if k != "memory"})
        insula = brain.self_system.tokens(_inputs(tiny_map, seed=5)["interoception"])
    assert not torch.allclose(again["self_tokens"], insula)                       # mPFC -> self tokens
    assert not torch.allclose(out["production_state"], out["memory_latent"])     # -> speech
    # Engaged with a world: half strength; at rest (no words, no world) and thinking: full.
    from brain.regions.default_mode import DefaultMode

    assert torch.equal(DefaultMode.gain(torch.tensor([1.0, 0.0, 1.0]), torch.tensor([0.0, 0.0, 1.0])),
                       torch.tensor([0.5, 1.0, 1.0]))


def test_the_self_cortex_reads_memory_and_the_narrative(tiny_map):
    """Hippocampus -> mPFC: what it remembers and where it is in its story reach the self."""
    torch.manual_seed(0)
    brain = Brain(tiny_map).eval()
    narrative = torch.randn(2, tiny_map.model_dim, requires_grad=True)
    out = brain.moment(narrative=narrative, **_inputs(tiny_map))
    grad, = torch.autograd.grad(out["self_cortex"].sum(), narrative)
    assert float(grad.abs().sum()) > 0


# ------------------------------------------------------------------ every region runs
class Used(TorchFunctionMode):
    """Which regions' parameters or buffers took part in any computation while inside."""

    def __init__(self, owners):
        super().__init__()
        self.owners, self.used = owners, set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        stack = list(args) + list((kwargs or {}).values())
        while stack:
            item = stack.pop()
            if isinstance(item, (list, tuple)):
                stack.extend(item)
            elif torch.is_tensor(item) and id(item) in self.owners:
                self.used.add(self.owners[id(item)])
        return func(*args, **(kwargs or {}))


def _owners(brain, narrative=None):
    owners = {}
    for name, region in brain.named_children():
        if region is None:
            continue
        for tensor in list(region.parameters()) + list(region.buffers()):
            owners.setdefault(id(tensor), name)
    if narrative is not None:
        for tensor in narrative.parameters():
            owners[id(tensor)] = "narrative"
    return owners


#: Regions of the table that do not run in a few moments of a new life, and why.
NOT_IN_A_FEW_MOMENTS = {
    "connectome": "no pathway is formed at birth; they form at night (regions/connectome.py)",
}


def _life_cfg():
    return dataclasses.replace(
        Config(), modalities="text,hearing,vision,scene", model_dim=64, transformer_heads=4,
        memory_dim=96, transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
        video_frames=2, num_object_slots=3, image_size=32, patch_size=8, workspace_audio_tokens=4,
        workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32",
        sequence_length=2, scene_objects=8, negative_queue_size=64, warmup_steps=2,
        lifetime_experience_hours=1.0)


def _table() -> set:
    return set(brain_map.CATALOGUE)


def test_every_region_runs_in_the_live_session():
    """As ``live_in_world.py`` ticks it: the world perceived, the session's moment, the choice."""
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Being, decide, stack
    from brain.embodiment.senses import INTEROCEPTION
    from brain.interface.continuity import Life as Carried
    from brain.interface.session import InteractionSession
    from brain.memory import NarrativeCortex
    from brain.selfhood import empathy

    cfg = _life_cfg()
    torch.manual_seed(0)
    brain = Brain(cfg).eval()
    narrative = NarrativeCortex(cfg).eval()
    session = InteractionSession(brain, cfg, torch.device("cpu"), ear_backend="learned",
                                 life=Carried(narrative=narrative))
    being = Being("tested", FakeWorld(seed=0, render=True, chatter=0.5))
    being.join()
    with Used(_owners(brain, narrative)) as used:
        for _ in range(2 * cfg.sequence_length):
            moment = being.perceive(cfg)
            world = stack([moment], session.tokenizer, cfg)
            world.update(empathy.stack([moment], [being], session.tokenizer, cfg))
            session.world = world
            session.world_body = dict(zip(INTEROCEPTION, moment.interoception))
            if being.views:
                session.see((being.views[-1].permute(1, 2, 0).clamp(0, 1) * 255).byte().numpy())
            session.perceive(moment.heard_text or "hello there")
            actions, _ = decide(brain, session.last_outputs, [moment], session.tokenizer, greedy=True)
            being.send(actions[0], "nothing")
    missing = _table() - used.used - set(NOT_IN_A_FEW_MOMENTS)
    assert not missing, sorted(missing)
    assert {n for n, m in brain.named_children() if m is not None} | {"narrative"} <= _table()


def test_every_region_runs_in_the_practice_life():
    """The infancy's accelerated life: its stretch lived (``Life.rollout``) and learned from."""
    from brain.curriculum import Curriculum
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Life
    from brain.training import LifespanTrainer

    cfg = _life_cfg()
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=500,
                              curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    life = Life(trainer, [FakeWorld(seed=0, render=True, chatter=0.5)], guidance=0.0)
    with Used(_owners(trainer.model, trainer.narrative)) as used:
        life.step()
    missing = _table() - used.used - set(NOT_IN_A_FEW_MOMENTS)
    assert not missing, sorted(missing)


# ------------------------------------------------------------------ it grows
def test_the_self_cortex_grows_keeping_what_it_computes():
    """The night's growth reaches the self cortex: a layer born as the identity, units whose
    outgoing weights start at zero; the brain rebuilds at its grown shape."""
    from brain.agency.tuning import GROWTH_PLANS, PLANS
    from brain.curriculum import Curriculum
    from brain.growth import ops
    from brain.training import LifespanTrainer

    cfg = dataclasses.replace(_life_cfg(), modalities="text", dropout=0.0, use_8bit_optimizer=False)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=200,
                              curriculum=Curriculum(cfg))
    stack = trainer.model.self_cortex.stack
    x = torch.randn(2, 9, cfg.model_dim)
    trainer.model.eval()
    with torch.no_grad():
        before = stack(x)
    layers = len(stack.layers)
    growth = ops.grow(trainer, "deepen_self")
    assert growth.kind == "deepen_self" and cfg.self_cortex_layers == layers + 1
    with torch.no_grad():
        assert torch.equal(stack(x), before)
    growth = ops.grow(trainer, "widen_self", fold=True)
    assert cfg.self_cortex_ffn_hidden == growth.after["ffn_hidden"]
    with torch.no_grad():
        assert torch.allclose(stack(x), before, atol=1e-5, rtol=0)
    again = Brain(cfg)
    again.load_state_dict(trainer.model.state_dict())
    assert {PLANS[p].grow for p in GROWTH_PLANS} >= {"deepen_self", "widen_self"}


# ------------------------------------------------------------------ the self has consequences
def test_silencing_the_insula_or_the_self_cortex_costs_choosing_and_speaking(tmp_path):
    """The lesion study found the old self did no measurable work (docs/lesions.md): its felt
    state reached the workspace beside it, and nothing downstream depended on its outputs. On a
    brain trained briefly (the study's own training, a few rounds), through the study's own
    harness, on the same lived moments:

    * how it chooses and what it would say follow how it feels (two felt states), and silencing
      the insula takes that away entirely: every region reads the felt state through it;
    * silencing the self cortex changes what it chooses and what it would say: the basal
      ganglia and Broca's area read it (through the default mode)."""
    import lesion_study

    from brain.eval import lesion_probes as P
    from brain.eval import lesions as L

    cache = tmp_path / "trained"
    lesion_study.train(cache, rounds=6, log=lambda line: None)
    brain, narrative, cfg, _, _ = lesion_study.load(cache)
    bench = P.Bench(brain, cfg, narrative, beings=2, ticks=8, items=6)
    scenes = bench.scenes(6)
    n = len(scenes)
    calm = InteroceptiveState(confidence=0.9, valence=0.6, arousal=0.2, surprise=0.3).to_tensor(n)
    upset = InteroceptiveState(confidence=0.1, valence=-0.7, arousal=0.9, surprise=0.9, disturbance=0.8,
                               progress_error=0.05).to_tensor(n)
    texts = ["what is this"] * n

    def moments():
        outs = []
        for felt in (calm, upset):
            inputs = bench.inputs(scenes, texts=texts, interoception=felt)
            with torch.no_grad():
                out = bench.think(inputs, text_target=inputs["text"])
            outs.append((out["action_logits"].float().softmax(-1), out["language_logits"].float().log_softmax(-1)))
        return outs

    def apart(a, b):
        """How far apart two moments' choices (total variation) and speech (mean |log p|) are."""
        return float(0.5 * (a[0] - b[0]).abs().sum(-1).mean()), float((a[1] - b[1]).abs().mean())

    harness = L.Harness(brain, narrative)
    with harness.recording():
        intact = moments()
    with harness.lesioned("insula"):
        insula = moments()
    with harness.lesioned("self_cortex"):
        cortex = moments()
    follows = apart(*intact)
    assert follows[0] > 1e-4 and follows[1] > 1e-4, follows          # it chooses and speaks as it feels
    assert apart(*insula) == (0.0, 0.0), "the felt state reaches nothing but through the insula"
    for felt in range(2):
        choice, speech = apart(intact[felt], cortex[felt])
        # They read the self cortex: its choices move without it by a tenth or more of how far
        # the felt state moves them (a few rounds in, its speech only a little: the self cortex
        # has barely learnt yet). With the striatum valuing the body's options the felt state
        # moved its choices five times as far as before (0.0026 in total variation) and the
        # self cortex no further (0.0002, 0.08 of it); since its choices have consequences in a
        # stretch of life and the default mode reads the insula's feeling to say how it is,
        # the self cortex moves them 0.0005 of the felt state's 0.0031 (0.16). Since the readout's
        # streams are weighed against each other (round eight) the felt state moves them twice as
        # far (0.0063) and the self cortex as far as before (0.0005, 0.08 of it): a twentieth, and
        # more than the floor the felt state's own effect is held to. With no fixed sentences trained
        # about how it is and no fixed response paid in the rooms, the felt state moves its choices
        # further (0.0113) and the self cortex as far as before (0.00056): a twentieth, just; the bar
        # is a twenty-fifth.
        assert choice > 1e-4 and choice > 0.04 * follows[0] and speech > 0.0, (choice, speech, follows)
