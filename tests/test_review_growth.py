"""A review of the offload path, partial nights, growth's budget and fit: what each pins.

Each test here failed on the code it was written against and passes on the fix beside it. The
CPU stands in for the card, as in tests/test_cpu_life.py (``Offload("cpu")``), with the tiny
Qwen3.5-shaped donor brain those tests use.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cpu_life import brain_pair, donor_cfg  # noqa: E402

from brain import offload  # noqa: E402
from brain.growth import ops, speed  # noqa: E402


def _speech_layer(model):
    """The first hybrid layer of the brain's speech (on the path of ``language_logits``)."""
    return next(m for n, m in model.named_modules() if n.startswith("language_production") and hasattr(m, "ffn"))


# ------------------------------------------------------------------ the offload path
def test_a_copy_of_an_offloaded_layer_computes_itself_not_the_layer_it_was_copied_from():
    # Growth deepens the workspace with a copy of its last layer (ops.identity_block: a deepcopy)
    # born as the identity. On the offload path that layer's forward is the offload's wrapper; a
    # copy must not compute, nor send its gradients to, the layer it was copied from.
    plain, moved, cfg = brain_pair()
    offload.Offload("cpu", stream_dtype=None).attach(moved)
    template = moved.prefrontal_cortex.workspace.layers[-1]
    block = ops.identity_block(template)
    x = torch.randn(1, 5, 64, requires_grad=True)
    out, _ = block(x)
    assert torch.equal(out, x)                                     # the identity, as it was born
    out.square().sum().backward()
    assert all(p.grad is None for p in template.parameters())
    assert any(p.grad is not None for p in block.parameters())
    ours = ops.identity_block(plain.prefrontal_cortex.workspace.layers[-1])
    assert torch.equal(block(x)[0], ours(x)[0])


def _widened(model, generator):
    """``model``'s first workspace layer widened by 64 units whose outgoing weights are not zero
    (as a trial's units are once they trained, when growth folds them in: ``ops._widen_ffn``,
    which puts new tensors in the parameters' place, ``param.data = ...``)."""
    ffn = model.prefrontal_cortex.workspace.layers[0].ffn
    gate, up, down = (torch.randn(64, 64, generator=generator) * 0.1 for _ in range(3))
    ops._widen_ffn(ffn, gate, up, down)
    return model.prefrontal_cortex.workspace.layers[0]


def test_a_layer_widened_after_it_reached_the_card_computes_and_learns_at_its_new_width():
    for budget, stream in ((None, None), (0, torch.bfloat16)):    # resident; streamed in bf16
        plain, moved, cfg = brain_pair(tie=False)
        offload.Offload("cpu", budget=budget, stream_dtype=stream).attach(moved)
        x = torch.randn(1, 5, 64)
        with torch.no_grad():
            moved.prefrontal_cortex.workspace.layers[0](x)         # its weights on the card
        ours, theirs = _widened(moved, torch.Generator().manual_seed(3)), _widened(plain, torch.Generator().manual_seed(3))
        if stream is not None:
            with torch.no_grad():
                for p in theirs.parameters():
                    p.copy_(p.to(stream).float())
        assert torch.equal(ours(x)[0], theirs(x)[0])
        ours(x)[0].square().sum().backward()
        theirs(x)[0].square().sum().backward()
        for (name, a), b in zip(theirs.named_parameters(), ours.parameters()):
            assert b.grad is not None and b.grad.shape == b.shape and torch.allclose(a.grad, b.grad), name


def test_autograd_grad_on_an_offloaded_layer_answers_with_its_gradient_and_leaves_grad_alone():
    # The night trains a growth's trial units and its pathways with torch.autograd.grad
    # (connectome_training.moments_step): kept on the card for .grad, the answer was None.
    plain, moved, cfg = brain_pair()
    offload.Offload("cpu", stream_dtype=None).attach(moved)
    state, tokens = torch.randn(1, 64), torch.randint(1, 200, (1, 16))
    answers = []
    for model in (plain, moved):
        weights = list(_speech_layer(model).ffn.parameters())
        loss = model.language_logits(state, tokens).square().mean()
        answers.append(torch.autograd.grad(loss, weights, allow_unused=True))
        assert all(w.grad is None for w in weights)
    assert all(a is not None and torch.equal(a, b) for a, b in zip(*answers))
    # .backward(inputs=...) still adds to .grad, as the plain path does.
    for model in (plain, moved):
        weights = list(_speech_layer(model).ffn.parameters())
        model.language_logits(state, tokens).square().mean().backward(inputs=weights)
    for a, b in zip(_speech_layer(plain).ffn.parameters(), _speech_layer(moved).ffn.parameters()):
        assert b.grad is not None and torch.equal(a.grad, b.grad)


def test_a_backward_pass_that_failed_does_not_stop_the_layers_on_the_card_learning():
    # A backward pass that raises (a card out of memory; the night's phases catch it and go on)
    # never reaches its end, where the gradients kept on the card are sent home.
    plain, moved, cfg = brain_pair()
    card = offload.Offload("cpu", stream_dtype=None).attach(moved)
    tokens = torch.randint(1, 200, (1, 16))
    state = torch.randn(1, 64, requires_grad=True)
    failed = []

    def out_of_memory(grad):
        if not failed:
            failed.append(True)
            raise RuntimeError("CUDA out of memory (as a card says it)")
        return grad

    state.register_hook(out_of_memory)
    try:
        moved.language_logits(state, tokens).square().mean().backward()
    except RuntimeError:
        pass
    assert failed
    moved.zero_grad(set_to_none=True)
    for model in (plain, moved):                                   # the next step, as the night's
        model.language_logits(state.detach(), tokens).square().mean().backward()
    for (name, a), b in zip(plain.named_parameters(), moved.parameters()):
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None:
            assert torch.allclose(a.grad, b.grad, rtol=1e-5, atol=1e-7), name
    assert not card._kept and card._kept_bytes == 0


def test_a_measurement_lets_go_of_the_card_before_the_next_one_measures_its_room():
    # ./hbp fit --measure times a night window, then tunes the night's rows, then the infancy's
    # beings, each with an offload of its own. One left holding its resident copies (its units
    # keep it alive: their forward is its method) takes the card's memory from the next, which
    # measures its room from what the card has free (Offload._rooms) and streams what it would
    # have kept: it times another placement than the life's.
    made = []

    def install(model):
        made.append(offload.Offload("cpu", stream_dtype=None).attach(model))
        return made[-1]

    cfg = donor_cfg()
    speed.time_night(cfg, windows=2, steps=1, offload=install)
    speed.tune_night(cfg, choices=(1,), offload=install, log=lambda _: None)
    speed.tune_infancy(cfg, choices=(1,), offload=install, log=lambda _: None)
    assert len(made) == 3
    for each in made:
        assert not each.units and each.resident_bytes == 0


def test_whole_night_steps_on_two_cards_learn_what_the_plain_path_learns():
    # Three media steps of the night's trainer (forward, backward through every objective with
    # each stack's layers checkpointed, the CPU's AdamW, the slow copy): the head and some layers
    # resident on the first card, some on the second, the rest streamed. Sent home at once, the
    # gradients are the plain path's bit for bit; summed on the card first, within rounding.
    import dataclasses

    cfg = dataclasses.replace(donor_cfg(), sequence_length=3, teacher="")
    trained = {}
    for name, options in (("plain", None), ("home at once", {"accumulate": False}), ("summed", {})):
        trainer, _ = speed._night_trainer(cfg, "cpu")
        if options is not None:
            sizes = sorted(offload.unit_bytes(u) for u in offload.units_of(trainer.model))
            card = offload.Offload(["cpu", "cpu"], budget=[sum(sizes[:4]), sum(sizes[:3])], stream_dtype=None,
                                   **options).attach_trainer(trainer)
            assert {e.card for e in card.units.values()} == {0, 1} and card.streamed_bytes > 0
            slow = offload.units_of(trainer.target)               # the slow copy computes there too
            assert slow and all(id(u) in card.units for u in slow)
        batch = speed.night_batch(cfg, trainer.model.language_production.vocab_size, 2, 3)
        for _ in range(3):
            torch.manual_seed(7)
            trainer.media_step(batch)
        trained[name] = trainer
    plain = trained["plain"]
    for name in ("home at once", "summed"):
        for part in ("model", "target"):
            for (key, a), b in zip(getattr(plain, part).named_parameters(), getattr(trained[name], part).parameters()):
                if name == "home at once":
                    assert torch.equal(a, b), (name, part, key)
                else:
                    assert torch.allclose(a, b, rtol=1e-4, atol=1e-4), (name, part, key)


def test_a_fused_optimizer_step_does_not_leave_a_stale_copy_on_the_card():
    # torch's fused AdamW steps the weights without moving their version counters: a copy kept
    # on the card while its master's counter stood still would have gone on computing the
    # weights as they were before the step.
    plain, moved, cfg = brain_pair()
    offload.Offload("cpu", stream_dtype=None).attach(moved)                  # every layer resident
    state, tokens = torch.randn(1, 64), torch.randint(1, 200, (1, 16))
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-2, fused=True) for m in (plain, moved)]
    for _ in range(2):
        for model, optimizer in zip((plain, moved), optimizers):
            optimizer.zero_grad()
            model.language_logits(state, tokens).float().pow(2).mean().backward()
            optimizer.step()
    with torch.no_grad():
        assert torch.allclose(plain.language_logits(state, tokens), moved.language_logits(state, tokens),
                              rtol=1e-5, atol=1e-6)


def test_by_night_the_life_computes_its_trainers_slow_copy_on_the_card_and_by_day_lets_it_go(tmp_path):
    from test_cpu_life import _living

    living = _living(tmp_path, donor_cfg(param_dtype="bf16"), "--compute", "offload:cpu,cpu")
    try:
        living.run(4)
        living._phases()
        trainer, card = living.trainer, living.offload
        assert trainer.offload is card
        for model in (trainer.model, trainer.target, living.model):
            assert all(id(u) in card.units for u in offload.units_of(model))
        living.trainer = None
        living._offload_to(living.model)                            # the morning
        assert set(card.units) == {id(u) for u in offload.units_of(living.model)}
    finally:
        living.close()


def _small_donor_on_meta(copies: int = 1):
    """small-donor's brain (1.32B, the owner's tomorrow) built on the meta device: its layers'
    sizes without their memory."""
    from brain import compute
    from brain.brain import Brain
    from brain.growth import fit
    from brain.hardware import sized

    cfg = compute.adapt(fit.new_life("small-donor"), "offload")
    with sized(cfg) as (counted, _):
        with torch.device("meta"):
            return [Brain(counted) for _ in range(copies)]


def test_on_an_8gb_card_the_night_leaves_room_for_training_its_language_head(monkeypatch):
    # A GTX 1080 (8 GB, 7.7 free beside its CUDA context) by night: the night's brain and the
    # living brain's on it. The head's backward needs its weight's gradient summed over the step
    # (1 GB in fp32), one chunk's gradient while it is computed (1 GB) and that chunk's logits'
    # gradient (rows x 64 x 248,320 x 4 bytes); the layers resident beside it must leave that.
    free = 7.7e9
    monkeypatch.setattr(offload.Offload, "free_bytes", lambda self, device=None: free)
    night, living = _small_donor_on_meta(2)
    units = offload.units_of(night)
    head = next(u for u in units if isinstance(u, torch.nn.Linear))
    largest = max(offload.unit_bytes(u) for u in units if u is not head)
    usable = free * offload.CARD_SHARE - offload.WORKING_BYTES - 2 * largest

    def training(rows):
        need = offload.head_training_bytes(head, rows)
        assert need["kept"] == head.weight.numel() * 4
        assert need["transient"] == need["kept"] + rows * offload.LOGIT_CHUNK * 248_320 * 4
        return need["kept"] + need["transient"]

    by_day = offload.Offload("cpu").attach(night).attach(living)
    assert by_day.resident_on[0] + training(4) > usable          # placed as by day, it would run out
    for rows in (1, 4, 8):
        card = offload.Offload("cpu", rows=rows).attach(night).attach(living)
        assert card.head_card == 0 and card.reserved_on[0] == training(rows)
        assert card.resident_on[0] + training(rows) <= usable, rows
        # What gradients kept on the card may take leaves the head's chunk its working memory.
        transient = training(rows) - head.weight.numel() * 4
        assert card._grad_room() == free - offload.WORKING_BYTES - transient
        print(f"{rows} rows: {card.describe()}; kept for the head's training {card.reserved_on[0] / 1e9:.2f} GB")
    assert by_day.head_card is None and by_day.reserved_on == [0.0]       # nothing trains by day
    import inspect

    from brain.regions.language_production import LanguageProductionCortex

    assert inspect.signature(LanguageProductionCortex.describe_terms).parameters["chunk"].default == offload.LOGIT_CHUNK


def test_tuning_the_nights_rows_places_the_brain_as_the_night_does_at_each_size(monkeypatch):
    made, seen = [], []

    def install(model):
        made.append(offload.Offload("cpu", stream_dtype=None).attach(model))
        return made[-1]

    real = speed._best

    def timed(run, repeats):
        seen.append((made[-1].rows, made[-1].head_card is not None and made[-1].reserved_on[0] > 0))
        return real(run, repeats)

    monkeypatch.setattr(speed, "_best", timed)
    speed.tune_night(donor_cfg(), choices=(1, 2), offload=install, log=lambda _: None)
    assert seen == [(1, True), (2, True)]


def test_a_night_step_the_card_cannot_hold_trains_its_rows_in_halves_instead_of_losing_them():
    import dataclasses

    cfg = dataclasses.replace(donor_cfg(), sequence_length=2, teacher="")
    trainers = [speed._night_trainer(cfg, "cpu")[0] for _ in range(2)]
    whole, halves = trainers
    for trainer in trainers:
        trainer.halve_when_full = True                   # as the life's night trainer has it
    batch = speed.night_batch(cfg, whole.model.language_production.vocab_size, 4, 2)
    from brain.regionparallel.corpus import rows_of

    def card_of_two_rows(module, args):
        if args[0].shape[0] > 2:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.02 GiB")

    head = whole.model.language_production.head
    hook = head.register_forward_pre_hook(card_of_two_rows)
    steps = whole.steps
    torch.manual_seed(11)
    metrics = whole.step("world", batch)                 # four rows: twice two
    assert whole.steps == steps + 2 and "loss" in metrics
    torch.manual_seed(11)
    for part in (rows_of(batch, 0, 2), rows_of(batch, 2, 4)):
        halves.step("world", part)
    for (name, a), b in zip(whole.model.named_parameters(), halves.model.parameters()):
        assert torch.equal(a, b), name
    hook.remove()
    # One row that does not fit fails as it did.
    hook = head.register_forward_pre_hook(lambda module, args: (_ for _ in ()).throw(
        torch.OutOfMemoryError("CUDA out of memory")))
    try:
        whole.step("world", rows_of(batch, 0, 1))
    except torch.OutOfMemoryError:
        pass
    else:
        raise AssertionError("one row that does not fit must fail")
    finally:
        hook.remove()
    # Measuring what fits (fit --measure's tuning) is told it does not, never trained in halves.
    measured = speed._night_trainer(cfg, "cpu")[0]
    measured.model.language_production.head.register_forward_pre_hook(card_of_two_rows)
    try:
        measured.step("world", batch)
    except torch.OutOfMemoryError:
        pass
    else:
        raise AssertionError("a measurement must hear that four rows do not fit")


#: The owner's placement plan (brain/placement.py's example): the brain in the Xeon's RAM, its layers
#: on the 1080 by day and on the 1080 and the 1070 by night; the world on the 1070.
OWNERS_PLAN = {
    "version": 1,
    "brain": {"machine": "owner", "mode": "offload", "card": "0", "cards": ["0", "1"], "image": "pascal"},
    "roles": {"world": {"machine": "owner", "card": "1", "image": "pascal"},
              "senses": {"machine": "laptop", "card": "0", "image": "gpu"},
              "asr": {"machine": "owner", "card": "cpu"}, "people": {"machine": "owner", "card": "cpu"},
              "advisor": {"machine": "owner", "card": "cpu", "threads": 6}, "gateway": {"machine": "owner"},
              "teacher": None},
    "shards": [], "preset": "small-donor", "pace": "lockstep", "tuning": {"night_rows": 4, "infancy_beings": 4},
}


def test_by_night_the_brain_never_takes_what_the_world_needs_of_its_card(monkeypatch):
    # The 1070 by night: the world holds little of it then (it draws nothing), so its free memory
    # says nearly all; but the world needs its 6 GB again (it may draw at any time, and does each
    # morning). The brain's layers, its working memory and its kept gradients stay within the rest.
    from brain import compute, placement

    total, free = 8.0e9, 7.4e9
    monkeypatch.setattr(offload.Offload, "free_bytes", lambda self, device=None: free)
    monkeypatch.setattr(offload.Offload, "total_bytes", lambda self, device=None: total)
    night, living = _small_donor_on_meta(2)
    largest = max(offload.unit_bytes(u) for u in offload.units_of(night) if not isinstance(u, torch.nn.Linear))
    world = 6.0e9
    for reserve, keeps in (({}, False), ({"cuda:1": world}, True), ({"cuda:1": 4.0e9}, True)):
        card = offload.Offload(["cuda:0", "cuda:1"], rows=4, reserve=reserve).attach(night).attach(living)
        used = {e.card for e in card.units.values()}
        if reserve.get("cuda:1") == world:
            # 8 GB less the world's 6 and the margin leaves less than a step's working memory: the
            # 1070 is the world's alone, and everything the 1080 cannot hold streams to the 1080.
            assert used == {0} and card.head_card == 0
            continue
        assert 1 in used
        on_world_card = card.resident_on[1] + card.reserved_on[1] + offload.WORKING_BYTES + 2 * largest
        held = reserve.get("cuda:1", world)
        assert (on_world_card + held + offload.RESERVE_MARGIN <= total + 1) == keeps, reserve
        if keeps:                                              # and what it keeps there in gradients
            room = card._grad_room("cuda:1")
            assert card.resident_on[1] + room + offload.WORKING_BYTES + held + offload.RESERVE_MARGIN <= total + 1
    # The plan says so, and the life reads it.
    env = placement.life_memory_env(OWNERS_PLAN, {"owner"})
    assert env["HBP_CARD_RESERVE_GB"] == "cuda:1=6"
    assert compute.card_reserves(env["HBP_CARD_RESERVE_GB"]) == {"cuda:1": 6.0e9}
    assert placement.life_memory_env(OWNERS_PLAN, {"laptop"}) == {}


def test_hbp_writes_what_the_parts_beside_the_brain_need_into_the_lifes_settings(monkeypatch):
    from test_hbp import _cfg, hbp

    cfg = _cfg("all", spark={"address": "owner"})
    cfg["placement"] = dict(OWNERS_PLAN)
    monkeypatch.setattr(hbp.socket, "gethostname", lambda: "owner")
    env = hbp.life_env(cfg)
    assert "--compute offload:cuda:0,cuda:1" in env["LIFE_ARGS"]
    assert env["HBP_CARD_RESERVE_GB"] == "cuda:1=6"


# ------------------------------------------------------------------ the budget
def test_a_life_whose_brain_is_in_the_pcs_ram_is_not_budgeted_as_the_spark(monkeypatch, tmp_path):
    # Every life's container mounts its life.env at /etc/hbp/life.env (deploy/compose.yaml), the
    # owner's PC's too: that alone made the PC's budget the Spark's plan (DGX OS, the Spark's
    # containers, the self-change gate at its limit) in place of the machine's own reserve.
    from brain.growth import budget as B

    ram = {"name": "CPU (12 cores)", "total": 128 * 2**30, "free": 100e9, "unified": True, "gpu": False}
    sign = tmp_path / "life.env"
    monkeypatch.setattr(B, "CONTAINER_SIGN", sign)
    for compute in ("offload:cuda:0,cuda:1", "cpu"):
        sign.write_text(f"LIFE_ARGS=--preset small-donor --device cpu --compute {compute} --lockstep\n")
        assert not B.on_the_spark(ram), compute
        assert B.neighbours(ram) == {} and B.headroom(ram) == max(0.1 * ram["total"], 2e9)
    # The Spark's own life (no --compute: its card decides) is the Spark's plan, as before: its
    # GB10 is one pool with its CPU. A card with memory of its own is a PC's, whatever its container
    # mounts (docs/local-test-report.md, issue 3): its own reserve, never the Spark's plan.
    sign.write_text("LIFE_ARGS=--preset spark-donor --modalities text,hearing,vision,scene\n")
    assert B.on_the_spark(ram) and B.on_the_spark({"gpu": True, "unified": True})
    assert not B.on_the_spark({"gpu": True, "unified": False})


def test_how_full_its_memory_is_is_read_without_loading_the_store(monkeypatch, tmp_path):
    # ./hbp fit and ./hbp grow ask only whether the episodic store is half full; they loaded the
    # whole store for it (at 250,000 episodes, its vectors and every episode's record).
    from brain.growth import owner
    from brain.memory.episodic import EpisodicStore

    real_load = torch.load
    checkpoint = tmp_path / "life.pt"
    store = EpisodicStore(8, 10)
    for i in range(6):
        store.write(torch.randn(8), text=f"moment {i}")
    store.save(checkpoint.with_name(checkpoint.name + ".episodes"))

    def no_load(*args, **kwargs):
        raise AssertionError("the store was loaded")

    monkeypatch.setattr(torch, "load", no_load)
    assert EpisodicStore.counts(checkpoint.with_name(checkpoint.name + ".episodes")) == (6, 10)
    assert owner.memory_filling(checkpoint) is True                  # 6 of 10: half full
    assert owner.memory_filling(tmp_path / "none.pt") is True        # unknown: planned as filling
    # A store saved before headers: its tensors mapped from the file, not read.
    episodes = checkpoint.with_name(checkpoint.name + ".episodes")
    episodes.with_name(episodes.name + EpisodicStore.HEADER_SUFFIX).unlink()
    asked = []

    def mapped(*args, **kwargs):
        asked.append(kwargs.get("mmap"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", mapped)
    assert EpisodicStore.counts(episodes) == (6, 10) and asked == [True]


def test_a_layer_grown_at_night_computes_on_the_card_at_once_and_leaves_it_when_taken_back():
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    plain, moved, cfg = brain_pair()
    trainer = LifespanTrainer(moved, cfg, torch.device("cpu"), total_steps=10, curriculum=Curriculum(cfg))
    card = offload.Offload("cpu", stream_dtype=None).attach_trainer(trainer)
    assert trainer.offload is card
    before = len(card.units)
    growth = ops.deepen(trainer)
    assert id(growth.block) in card.units and id(growth.replica) in card.units    # the layer and its slow copy
    assert len(card.units) == before + 2
    x = torch.randn(1, 5, 64)
    assert torch.equal(growth.block(x)[0], x)                       # on the card, as the identity it was born
    growth.take_back()
    assert id(growth.block) not in card.units and len(card.units) == before
    assert "forward" not in vars(growth.block)



def test_the_pcs_budget_counts_what_shares_its_ram_with_the_brain(monkeypatch):
    # The Xeon holds the brain, and beside it the world's container, the speech recogniser and the
    # household's models on its CPU, and the advisor: ./hbp fit counts them; the life's growth
    # budget did not (HBP_NEIGHBOURS_GB was never written), so its room was the machine's alone.
    from brain import placement
    from brain.growth import budget as B
    from brain.growth import fit
    from test_hbp import _cfg, hbp

    others = ["world", "asr", "people", "advisor", "gateway"]
    counted = sum(fit._host_neighbours(others, ["asr", "people", "advisor"]).values())
    env = placement.life_memory_env(OWNERS_PLAN, {"owner"})
    assert env["HBP_NEIGHBOURS_GB"] == f"{counted / 1e9:.1f}" and counted > 5e9
    cfg = _cfg("all", spark={"address": "owner"})
    cfg["placement"] = dict(OWNERS_PLAN)
    monkeypatch.setattr(hbp.socket, "gethostname", lambda: "owner")
    assert hbp.life_env(cfg)["HBP_NEIGHBOURS_GB"] == env["HBP_NEIGHBOURS_GB"]
    # In the life on the PC (its settings put the brain in RAM), the budget subtracts it.
    ram = {"name": "CPU (12 cores)", "total": 128 * 2**30, "free": 100e9, "unified": True, "gpu": False}
    monkeypatch.setattr(B, "CONTAINER_SIGN", Path("/nonexistent/life.env"))
    alone = B.measure_config(fit.new_life("cpu"), memory=dict(ram))
    monkeypatch.setenv("HBP_NEIGHBOURS_GB", env["HBP_NEIGHBOURS_GB"])
    beside = B.measure_config(fit.new_life("cpu"), memory=dict(ram))
    assert alone.for_state - beside.for_state == float(env["HBP_NEIGHBOURS_GB"]) * 1e9
    # A brain on the CPU alone is told the same; a Spark's life (its brain resident) is not.
    cpu_only = dict(OWNERS_PLAN, brain={"machine": "owner", "mode": "cpu", "card": "cpu"})
    # What the advisor gives back on a night it yields (docs/advisor.md) is said beside it.
    assert set(placement.life_memory_env(cpu_only, {"owner"})) == {"HBP_NEIGHBOURS_GB", "HBP_ADVISOR_NIGHT_GB"}
    spark = dict(OWNERS_PLAN, brain={"machine": "owner", "mode": "resident", "card": "0"})
    assert placement.life_memory_env(spark, {"owner"}) == {}


def test_after_a_night_that_left_a_phase_behind_the_living_brain_gets_the_room_the_phase_lets_go(
        tmp_path, monkeypatch):
    # A phase left behind at the night's end still computes with the night's brain, holding its
    # memory on the card: the room measured then is a fraction of the card's, and the living brain
    # placed in it would stream all day what it could keep.
    import threading

    from brain.agency.night import NightReport
    from test_cpu_life import _living

    hold = threading.Event()
    phase = threading.Thread(target=hold.wait, name="night-tune", daemon=True)
    monkeypatch.setattr(offload.Offload, "free_bytes",
                        lambda self, device=None: 1e8 if phase.is_alive() else 1e12)   # the card, held
    living = _living(tmp_path, donor_cfg(param_dtype="bf16"), "--compute", "offload:cpu")
    try:
        living._phases()
        phase.start()
        report = NightReport(window="01:00-05:00", began="01:00", abandoned="tune", behind=[phase])
        living.LEFT_BEHIND_WAIT = 0.05
        living._woke(report)
        card = living.offload
        assert card.resident_bytes == 0 and card.streamed_bytes > 0       # placed in what was left
        hold.set()
        phase.join(5)
        living._replace_when_free()                                       # the next tick
        assert card.resident_bytes > 0 and card.streamed_bytes == 0       # the room it let go
        assert set(card.units) == {id(u) for u in offload.units_of(living.model)}
        # A phase that ends within the wait: the living brain is placed once, with the room.
        phase2 = threading.Thread(target=lambda: None, name="night-connect")
        phase2.start()
        living._offload_after(NightReport(window="01:00-05:00", began="01:00", abandoned="connect", behind=[phase2]))
        assert card.resident_bytes > 0 and not living._replace_after
    finally:
        living.close()



def test_the_advisors_weights_are_counted_by_night_too_and_by_day_once(monkeypatch):
    # The being consults its advisor at night too: its weights (mapped from its file, 21 GB) stay
    # resident beside the night's training, so the night's budget counts them as the day's does.
    from brain import machines, placement
    from brain.growth import fit
    from test_advisor import OWNER

    owner, laptop = fit.parse_spec(OWNER), fit.parse_spec("laptop=2060")
    where = fit._where(fit.request([owner, laptop], fit.place([owner, laptop])))
    rows = {}
    for roles in (where["roles"], [r for r in where["roles"] if r != "advisor"]):
        rows["advisor" in roles] = fit._count(fit.new_life("small-donor"), "small-donor", owner, [], roles, "8bit",
                                              True, **{k: v for k, v in where.items() if k != "roles"})
    beside, alone = rows[True], rows[False]
    assert beside["night_gb"] - alone["night_gb"] == pytest.approx(machines.advisor_gb(), abs=0.15)
    assert beside["day_gb"] - alone["day_gb"] == pytest.approx(machines.advisor_gb(), abs=0.15)   # once
    assert beside["night"]["mode"] == "whole"                       # small-donor trains whole even so
    env = placement.life_memory_env(OWNERS_PLAN, {"owner"})
    gone = dict(OWNERS_PLAN, roles={k: v for k, v in OWNERS_PLAN["roles"].items() if k != "advisor"})
    without = placement.life_memory_env(gone, {"owner"})
    assert float(env["HBP_NEIGHBOURS_GB"]) - float(without["HBP_NEIGHBOURS_GB"]) == pytest.approx(
        machines.advisor_gb(), abs=0.15)
