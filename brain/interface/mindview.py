"""One snapshot of everything worth seeing: the brain, the self, its choices, its helpers.

The page at ``/mind`` polls ``/api/mind`` and draws what this returns. Every number is
read from something measured — how much each region's output changed since the last
moment against its usual change (forward hooks, ``RegionProbe``), the self's
interoceptive state, the policy's own distribution, the Mind's records — and nothing is
computed here for the sake of the picture. When a piece is absent (no Mind, no enrolled
devices, nothing perceived yet) it is reported absent rather than drawn as zero — and a
region the brain was made without (``map.absent``: a sense left out of its modalities)
is drawn as absent, never as idle.

``body`` is the self's body schema (``brain/selfhood/body.py``): the Mind's own when it
has one; otherwise, when a coordinator in another process writes ``status.json``, a
body read from that file here, so the panel shows the same parts either way.
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional

# Where each region sits on the map, roughly as information flows: senses on the left,
# the workspace and memory in the middle, the self and choosing on the right. The edges
# are the connections between these regions that the brain map traces in a moment of a
# life (``scripts/brain_map.py``, ``docs/img/brain-map.json``: ``Brain.think``), and the
# two only a conversation's loop makes (``LIVE_EDGES``) — not a claim about anatomy.
# ``tests/test_interfaces_mind.py`` holds them to the map both ways: none drawn that the
# code does not have, none the map traces between two of these regions left out.
REGIONS: Dict[str, Dict[str, object]] = {
    "visual_cortex":       {"label": "Vision",            "x": 0.08, "y": 0.22, "group": "sense"},
    "auditory_cortex":     {"label": "Hearing",           "x": 0.08, "y": 0.50, "group": "sense"},
    "language_cortex":     {"label": "Reading",           "x": 0.08, "y": 0.78, "group": "sense"},
    "thalamus":            {"label": "Thalamus",          "x": 0.28, "y": 0.50, "group": "relay"},
    "brainstem":           {"label": "Brainstem",         "x": 0.28, "y": 0.90, "group": "relay"},
    "prefrontal_cortex":   {"label": "Workspace",         "x": 0.47, "y": 0.42, "group": "core"},
    "association":         {"label": "Association",       "x": 0.47, "y": 0.14, "group": "core"},
    "hippocampus":         {"label": "Memory",            "x": 0.47, "y": 0.74, "group": "memory"},
    "cerebellum":          {"label": "Prediction",        "x": 0.66, "y": 0.14, "group": "core"},
    "hypothalamus":        {"label": "Drives",            "x": 0.66, "y": 0.90, "group": "self"},
    # The self's regions (docs/brain-anatomy.md): the felt state, appraisal, monitoring and
    # control, agency, self and other, its cortex and self-model, and the neuromodulators.
    "insula":              {"label": "Insula",            "x": 0.70, "y": 0.62, "group": "self"},
    "amygdala":            {"label": "Amygdala",          "x": 0.58, "y": 0.62, "group": "self"},
    "anterior_cingulate":  {"label": "Cingulate",         "x": 0.70, "y": 0.34, "group": "self"},
    "parietal":            {"label": "Parietal",          "x": 0.78, "y": 0.42, "group": "self"},
    "temporoparietal":     {"label": "Self/other",        "x": 0.78, "y": 0.72, "group": "self"},
    "self_cortex":         {"label": "Self cortex",       "x": 0.60, "y": 0.50, "group": "self"},
    "default_mode":        {"label": "Default mode",      "x": 0.76, "y": 0.56, "group": "self"},
    "vta":                 {"label": "Dopamine",          "x": 0.44, "y": 0.96, "group": "relay"},
    "locus_coeruleus":     {"label": "Noradrenaline",     "x": 0.56, "y": 0.96, "group": "relay"},
    "basal_forebrain":     {"label": "Acetylcholine",     "x": 0.20, "y": 0.66, "group": "relay"},
    "inquiry":             {"label": "Curiosity",         "x": 0.86, "y": 0.22, "group": "choose"},
    "basal_ganglia":       {"label": "Choosing",          "x": 0.88, "y": 0.50, "group": "choose"},
    "language_production": {"label": "Speaking",          "x": 0.88, "y": 0.80, "group": "choose"},
}
EDGES: List[List[str]] = [
    # the senses into the relay and the workspace
    ["visual_cortex", "thalamus"], ["auditory_cortex", "thalamus"],
    ["visual_cortex", "prefrontal_cortex"], ["auditory_cortex", "prefrontal_cortex"],
    ["language_cortex", "prefrontal_cortex"], ["thalamus", "prefrontal_cortex"],
    ["brainstem", "prefrontal_cortex"],
    # association: word-to-object binding
    ["visual_cortex", "association"], ["language_cortex", "association"],
    # memory: updated from the workspace, recalled into it, read by everything after it
    ["prefrontal_cortex", "hippocampus"], ["hippocampus", "prefrontal_cortex"],
    ["hippocampus", "thalamus"],                  # top-down context: the gain on the senses
    ["hippocampus", "cerebellum"], ["hippocampus", "basal_ganglia"], ["hippocampus", "hypothalamus"],
    ["hippocampus", "inquiry"], ["hippocampus", "language_production"],
    ["hippocampus", "amygdala"], ["hippocampus", "anterior_cingulate"], ["hippocampus", "parietal"],
    ["hippocampus", "self_cortex"],               # hippocampus -> mPFC
    # prediction
    ["prefrontal_cortex", "cerebellum"],          # surprise: the guess against the workspace
    ["cerebellum", "locus_coeruleus"],            # surprise -> noradrenaline
    # the felt state (insula), next moment: the self tokens, the relay, the nuclei, the cingulate;
    # the body's state relayed to it by the thalamus
    ["thalamus", "insula"], ["insula", "hypothalamus"],
    ["insula", "prefrontal_cortex"], ["insula", "thalamus"], ["insula", "vta"],
    ["insula", "locus_coeruleus"], ["insula", "basal_forebrain"], ["insula", "anterior_cingulate"],
    ["insula", "parietal"], ["insula", "temporoparietal"], ["insula", "self_cortex"],
    # the amygdala: from the workspace's percepts, memory and the appraisals; to the senses' gain
    ["prefrontal_cortex", "amygdala"], ["parietal", "amygdala"], ["anterior_cingulate", "amygdala"],
    ["vta", "amygdala"], ["locus_coeruleus", "amygdala"], ["amygdala", "thalamus"],
    ["amygdala", "locus_coeruleus"], ["amygdala", "self_cortex"],
    # its lateral nucleus (round eight): the felt state as the insula holds it, and who is upset
    ["insula", "amygdala"], ["temporoparietal", "amygdala"],
    # the anterior cingulate: monitoring, and control to the striatum and the workspace
    ["prefrontal_cortex", "anterior_cingulate"], ["language_production", "anterior_cingulate"],
    ["basal_ganglia", "anterior_cingulate"], ["anterior_cingulate", "insula"],
    ["anterior_cingulate", "basal_ganglia"], ["anterior_cingulate", "prefrontal_cortex"],
    ["anterior_cingulate", "self_cortex"],
    # the parietal cortex and the temporoparietal junction
    ["basal_ganglia", "parietal"], ["parietal", "self_cortex"],
    ["prefrontal_cortex", "temporoparietal"], ["temporoparietal", "self_cortex"],
    # the self cortex and the default mode
    ["prefrontal_cortex", "self_cortex"], ["self_cortex", "default_mode"],
    ["insula", "default_mode"],                   # the feeling it reports and predicts
    ["basal_ganglia", "default_mode"], ["default_mode", "prefrontal_cortex"],
    ["default_mode", "basal_ganglia"], ["default_mode", "language_production"],
    # the neuromodulators' broadcast
    ["vta", "basal_ganglia"], ["locus_coeruleus", "prefrontal_cortex"],
    ["basal_forebrain", "thalamus"],
    ["visual_cortex", "basal_forebrain"],          # how sure sight is: the senses' weight
    ["basal_forebrain", "prefrontal_cortex"],      # acetylcholine's mix of the senses in the readout
    # choosing and the relay: the basal ganglia's loop through the thalamus
    ["basal_ganglia", "thalamus"],
    ["hypothalamus", "brainstem"],                # the regulated drives, next moment
    ["hypothalamus", "basal_ganglia"],            # drives and felt needs pull on choosing
    ["prefrontal_cortex", "basal_ganglia"],       # the striatum values each option the workspace holds
    ["language_cortex", "basal_ganglia"],         # which words it heard: the striatum's attention over them
    # asking and speaking
    ["visual_cortex", "inquiry"], ["prefrontal_cortex", "language_production"],
    # only a conversation's loop (LIVE_EDGES)
    ["locus_coeruleus", "basal_ganglia"], ["hypothalamus", "insula"],
]
#: Drawn edges a conversation's loop makes that ``Brain.think`` — which the brain map
#: traces — does not, and where.
LIVE_EDGES: Dict[tuple, str] = {
    ("locus_coeruleus", "basal_ganglia"): "Mind.decide: noradrenaline's exploration temperature divides "
                                          "the policy's logits",
    ("hypothalamus", "insula"): "InteractionSession.perceive: the self-loop reads the drives the "
                                "hypothalamus regulated and the progress it expects",
}


def _thinking_snapshot(mind):
    from ..agency.thinking import snapshot

    return snapshot(mind)


CHANNELS = ("surprise", "learning_progress", "progress_error", "familiarity", "control",
            "curiosity_drive", "boredom_drive", "sleep_pressure", "parts_available",
            "compute_available", "disturbance")

# >>> embodiment: a brain with a body (``brain/embodiment/``) has three more regions on its
# map — what it sees of the world, what moves it, and its inner compass (the entorhinal cortex,
# beside memory: which way it faces and where it is, by its own moves and what it sees) — drawn
# only for such a brain.
EMBODIED_REGIONS: Dict[str, Dict[str, object]] = {
    "scene_cortex": {"label": "Scene", "x": 0.18, "y": 0.06, "group": "sense"},
    "motor_cortex": {"label": "Motor", "x": 0.97, "y": 0.06, "group": "choose"},
    "entorhinal": {"label": "Inner compass", "x": 0.36, "y": 0.80, "group": "memory"},
}
EMBODIED_EDGES: List[List[str]] = [
    ["scene_cortex", "prefrontal_cortex"], ["prefrontal_cortex", "motor_cortex"],
    ["hippocampus", "motor_cortex"], ["scene_cortex", "motor_cortex"],
    ["scene_cortex", "cerebellum"],               # the efference model reads the things and body
    ["hypothalamus", "motor_cortex"],             # drives and felt needs pull on acting
    ["basal_ganglia", "motor_cortex"],            # those values join the motor cortex's choice of target
    # the action sent, as the world answers it: its efference copy, next moment
    ["motor_cortex", "cerebellum"], ["motor_cortex", "scene_cortex"],
    # its own voice, expected (round eight): the cerebellum's forward model of its speech, taken
    # from what the ear hands the relay and the workspace
    ["cerebellum", "thalamus"], ["cerebellum", "prefrontal_cortex"],
    # the brainstem's instincts (regions/instincts.py): their push on acting, and a startle's arousal
    ["brainstem", "motor_cortex"], ["brainstem", "locus_coeruleus"], ["brainstem", "amygdala"],
    # the inner compass (regions/compass.py): its own moves in (the efference copy, next moment) and the
    # needs pressing on its way back; its token to the workspace, its way back to acting, and where it
    # believes it is and which way it faces to the body sense the scene cortex reads (wiring.believed)
    ["motor_cortex", "entorhinal"], ["hypothalamus", "entorhinal"],
    ["entorhinal", "prefrontal_cortex"], ["entorhinal", "motor_cortex"], ["entorhinal", "scene_cortex"],
]
WORLD_CHANNELS = ("energy", "rest", "warmth", "pain", "health")


def regions_of(brain) -> Dict[str, Dict[str, object]]:
    """The map's regions for ``brain``: the embodied ones only when it has a body."""
    if getattr(brain, "motor_cortex", None) is None:
        return REGIONS
    return {**REGIONS, **EMBODIED_REGIONS}


def edges_of(brain) -> List[List[str]]:
    """The map's edges for ``brain``: the embodied ones too only when it has a body."""
    if getattr(brain, "motor_cortex", None) is None:
        return EDGES
    return EDGES + EMBODIED_EDGES
# <<< embodiment


class RegionProbe:
    """How much each region's output changed since the last moment, against its usual change,
    measured where its work actually runs.

    ``BrainProbe`` hooks each region's ``forward``. Several regions do their work
    through other methods — the self's regions through the self-loop's ``observe`` and their
    own methods (a nucleus with no submodule is never measured: its gains are parameters
    alone), prediction through
    ``predict_next_passive``, association through its projectors — so their
    ``forward`` never runs and a forward-only probe reads them as idle, which a picture
    would then show as a quiet self. Here each region's own module *and* its direct
    submodules are hooked, and each part is read by how much its output changed since it
    last ran, against its own usual change (``brain.instrumentation.ChangeMeter``: a running
    mean and variance, the change as a z-score squashed to 0..1). A region reads as the
    most changed of its parts that ran since the last snapshot (its last reading if none
    did): steady low, a sudden change high. The regions are those it is given (the map's,
    ``regions_of``): a region added there is read with no change here.

    A region nothing has measured is absent from the snapshot, never zero: the page
    draws it as "not measured", because idle and unobserved are different claims.
    """

    def __init__(self, brain, regions=REGIONS, window: int = 100):
        # What each hook keeps is on the device that ran the region, not a number — reading
        # it would sync the device after every module of every moment. The snapshot a frame
        # asks for reads them all at once.
        from ..instrumentation import ChangeMeter

        self._meter = ChangeMeter(window=window)
        self._parts: Dict[str, List[tuple]] = {}
        self._shown: Dict[str, float] = {}
        self._handles = []
        for name in regions:
            module = getattr(brain, name, None)
            if module is None or not hasattr(module, "register_forward_hook"):
                continue
            for index, part in enumerate([module, *module.children()]):
                self._parts.setdefault(name, []).append((name, index))
                self._handles.append(part.register_forward_hook(self._hook((name, index))))
            if callable(getattr(module, "level", None)):
                # A neuromodulator (dopamine, noradrenaline, acetylcholine) is asked for its level by
                # name, never called as a module, so no forward hook sees it.
                self._parts.setdefault(name, []).append((name, "level"))
                self._handles.append(_LevelTap(module, self._hook((name, "level"))))

    def _hook(self, key: tuple):
        def hook(_module, _inputs, output) -> None:
            self._meter.feed(key, output)
        return hook

    def snapshot(self) -> Dict[str, float]:
        """Each measured region's change since the last moment against its usual change, 0..1
        (see the class). Regions nothing has measured yet are left out. The changes are taken off
        their devices here, one transfer per device."""
        fresh = self._meter.read()
        read = self._meter.values()
        for name, parts in self._parts.items():
            now = [fresh[key] for key in parts if key in fresh]
            if now:
                self._shown[name] = max(now)
            elif name not in self._shown and any(key in read for key in parts):
                self._shown[name] = max(read[key] for key in parts if key in read)
        return dict(self._shown)

    def remove(self) -> None:
        """Take every hook off the brain."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


class _LevelTap:
    """``module.level`` with each answer also given to ``hook``; ``remove`` takes it off again."""

    def __init__(self, module, hook):
        self._module, level = module, module.level

        def tapped(*args, **kwargs):
            out = level(*args, **kwargs)
            if out is not None:
                hook(module, args, out)
            return out
        module.level = tapped

    def remove(self) -> None:
        """The region's own ``level`` back: nothing listens to it any more."""
        self._module.__dict__.pop("level", None)


class MindView:
    """Holds the probe and the short histories the page draws as trails."""

    def __init__(self, session=None, mind=None, devices_status: Optional[Path] = None,
                 history: int = 120):
        self.session = session
        self.mind = mind
        self.devices_status = devices_status
        self.probe = None
        self.affect_trail: Deque[Dict[str, float]] = deque(maxlen=history)
        self.confidence_trail: Deque[float] = deque(maxlen=history)
        self._last_step = None
        self._file_body = None                    # a body read from status.json
        if session is not None:
            self.probe = RegionProbe(session.model, regions=regions_of(session.model))  # embodiment

    # -------------------------------------------------------------- pieces
    def _self(self) -> Optional[Dict[str, object]]:
        """The self panel: its interoceptive state (valence, arousal, confidence and each channel), its
        mood and appraisal from the affect core, and the trails of affect and confidence, which grow by
        one point per new step. None before it has observed itself."""
        session = self.session
        observation = getattr(session, "self_observation", None) if session else None
        if not observation:
            return None
        state = observation["state"]
        model = getattr(session, "model", None)
        shown = CHANNELS + (WORLD_CHANNELS if getattr(model, "motor_cortex", None) is not None
                            else ())                                     # embodiment
        out: Dict[str, object] = {
            "valence": float(state.valence), "arousal": float(state.arousal),
            "confidence": float(state.confidence),
            "channels": {name: float(getattr(state, name, 0.0)) for name in shown},
            "describe": state.describe(),
        }
        try:
            from ..selfhood.affect import AffectCore

            affect = AffectCore.to_affect(observation["affect"])
            out["mood"] = affect.describe()
            out["appraisal"] = {"novelty": affect.novelty, "goal_congruence": affect.goal_congruence,
                                "certainty": affect.certainty, "control": affect.control}
        except Exception:
            out["mood"] = ""
        step = getattr(getattr(session, "state", None), "steps", None)
        if step != self._last_step:
            self._last_step = step
            self.affect_trail.append({"valence": out["valence"], "arousal": out["arousal"]})
            self.confidence_trail.append(out["confidence"])
        out["trail"] = list(self.affect_trail)
        out["confidence_trail"] = list(self.confidence_trail)
        return out

    def _choosing(self) -> Optional[Dict[str, object]]:
        """The choosing panel: the policy's last distribution, the last dozen decisions with how each
        changed its confidence, what each instrument is worth to it, its goal, its advisors and
        consultants, and what it is thinking. None without a Mind."""
        mind = self.mind
        if mind is None:
            return None
        recent = mind.decisions[-12:]
        last = recent[-1] if recent else None
        goal = None
        if mind.goal is not None:
            goal = {"domain": mind.goal.domain, "reason": mind.goal.reason,
                    "progress": mind.progress_on_goal(), "wanting": bool(mind.want)}
        return {
            "probabilities": dict(last.probabilities) if last else {},
            "recent": [{"action": d.action, "instrument": d.instrument,
                        "before": d.confidence_before, "after": d.confidence_after,
                        "reward": d.reward, "time": d.timestamp} for d in recent],
            "value": mind.instrument_value(),
            "goal": goal,
            "advisors": mind.advisors.state(),
            "innate": mind.advisors.priors(),
            "consultants": sorted(mind.instruments.consultants),
            "carried": list(getattr(mind, "carried", []) or []),
            "consultable": (list(mind.consultable()) if hasattr(mind, "consultable")
                            else sorted(mind.instruments.consultants)),
            "voice": mind.instruments.voice is not None,
            # >>> think: what it is thinking (its inner speech; brain/agency/thinking.py)
            "thinking": _thinking_snapshot(mind),
            # <<< think
        }

    def _tools(self) -> Optional[Dict[str, object]]:
        """The tools waiting for the owner's approval and those approved, by name. None without a Mind."""
        mind = self.mind
        if mind is None:
            return None
        box = mind.toolbox
        return {
            "pending": [{"name": t.name, "description": t.description,
                         "parameters": t.parameters, "source": t.source}
                        for t in sorted(box.pending.values(), key=lambda t: t.name)],
            "approved": [{"name": t.name, "network": bool(getattr(t, "needs_network", False)),
                          "authored": bool(getattr(t, "authored", False))}
                         for t in sorted(box.tools.values(), key=lambda t: t.name)],
        }

    def _memory(self) -> Optional[Dict[str, object]]:
        """The memory panel: how many episodes it holds, the eight most recent (newest first), the last
        turns of dialogue, and its age. None without a session."""
        session = self.session
        if session is None:
            return None
        # The store is a ring buffer: unfilled slots are None, and slot order is not
        # time order once it wraps. Most recent first, by when each was written.
        stored = [e for e in getattr(session.episodic, "episodes", []) if e is not None]
        episodes = sorted(stored, key=lambda e: e.timestamp)[-8:]
        dialogue = session.state.recent_dialogue(8) if hasattr(session.state, "recent_dialogue") else []
        return {
            "episodes": len(session.episodic),
            "recent": [{"text": e.text[:160], "source": e.source or "seen",
                        "age_years": e.age_years, "salience": e.salience}
                       for e in reversed(episodes)],
            "dialogue": [{"speaker": t.speaker, "text": t.text[:300]} for t in dialogue],
            "age_years": float(getattr(session.state, "age_years", 0.0)),
        }

    def _connections(self) -> Optional[Dict[str, object]]:
        """The connections it formed between its regions (``regions/connectome.py``):
        each from the region its source summarises to the region(s) its target enters,
        with how much it moved its target lately. Absent when the brain has no
        connectome; an empty list when it has formed none yet."""
        model = getattr(self.session, "model", None) if self.session is not None else None
        connectome = getattr(model, "connectome", None)
        if connectome is None:
            return None
        from ..regions.connectome import SOURCE_REGIONS, TARGET_REGIONS, unkey

        born = connectome.born
        formed = []
        for name in connectome.pathways:
            source, target = unkey(name)
            formed.append({"name": name, "source": source, "target": target,
                           "from": SOURCE_REGIONS.get(source),
                           # only into regions this brain was made with
                           "to": [r for r in TARGET_REGIONS.get(target, ())
                                  if getattr(model, r, None) is not None],
                           "contribution": float(connectome.contribution.get(name, 0.0)),
                           "born": int(born.get(name, 0))})
        return {"formed": formed, "max": connectome.max_pathways,
                "events": [{"kind": e.kind, "pathway": e.pathway, "step": e.step}
                           for e in connectome.events[-8:]]}

    def _status_file(self) -> Optional[dict]:
        path = self.devices_status
        if path is None or not Path(path).exists():
            return None
        try:
            status = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return None
        return status if isinstance(status, dict) else {"devices": status}

    def _body(self) -> Optional[Dict[str, object]]:
        """Its body schema's snapshot: the Mind's own body, or else one kept up to date from the
        coordinator's ``status.json``. None when there is neither."""
        body = getattr(self.mind, "body", None) if self.mind is not None else None
        if body is None:
            status = self._status_file()
            if status is None:
                return None
            if self._file_body is None:
                from ..selfhood.body import Body

                self._file_body = Body()
            self._file_body.update(status)
            body = self._file_body
        return body.snapshot()

    def _devices(self) -> Optional[Dict[str, object]]:
        """The devices enrolled with the coordinator, as its ``status.json`` lists them: whether each is
        connected or revoked, what work it takes and is doing, how much it finished or failed, and its
        GPU. None when there is no status file."""
        status = self._status_file()
        if status is None:
            return None
        rows = status.get("devices", status if isinstance(status, list) else [])
        return {"devices": [{
            "name": r.get("name"), "connected": bool(r.get("connected")),
            "revoked": bool(r.get("revoked")), "kinds": r.get("kinds", []),
            "current": r.get("current", []), "done": r.get("done", 0),
            "failed": r.get("failed", 0), "reason": r.get("reason"),
            "gpu": ((r.get("capabilities") or {}).get("gpu") or {}).get("name")
            if isinstance((r.get("capabilities") or {}).get("gpu"), dict) else None,
        } for r in rows], "updated": status.get("time")}

    # >>> embodiment
    def _compass(self) -> Optional[Dict[str, object]]:
        """Its inner compass's readings by part (``Compass.readings``) at the session's last moment:
        which way it believes it faces and how surely, where it believes it is, the places and goals it
        knows, its way back, what it learned of its own moves. None without a compass or a moment of it."""
        from ..regions.compass import compass_of

        model = getattr(self.session, "model", None) if self.session is not None else None
        region = compass_of(model) if model is not None else None
        outputs = getattr(self.session, "last_outputs", None)
        if region is None or not isinstance(outputs, dict):
            return None
        return region.readings(outputs) or None

    def _world(self) -> Optional[Dict[str, object]]:
        """Its body in a world, as the live loop (``live_in_world.py``) last set it on the
        session: the action it sent, what it aimed at, its needs, the agency its
        cerebellum attributes to what changed, what happened. Absent without a world."""
        status = getattr(self.session, "embodied", None) if self.session is not None else None
        return dict(status) if isinstance(status, dict) else None
    # <<< embodiment

    # ------------------------------------------------------------ snapshot
    def snapshot(self) -> Dict[str, object]:
        """Everything the ``/mind`` page draws, read now: the region map (with the regions it was made
        without marked absent), each region's activity, the connections it formed, and the self,
        choosing, tools, memory, devices and body panels, and a body's world and inner compass. A panel
        with nothing behind it is None."""
        regions = self.probe.snapshot() if self.probe is not None else {}
        # Regions this brain was made without are absent, which the page draws as such
        # — not as idle, and not as "not running now".
        cfg = getattr(self.session, "cfg", None)
        if cfg is not None:
            from ..modalities import absent_regions

            absent = absent_regions(cfg)
        else:
            absent = {}
        return {
            "time": time.time(),
            "map": {"regions": regions_of(getattr(self.session, "model", None)),     # embodiment
                    "edges": edges_of(getattr(self.session, "model", None)), "absent": absent},
            "world": self._world(),                                                # embodiment
            "compass": self._compass(),                                            # embodiment
            "activity": regions,
            "connections": self._connections(),
            "self": self._self(),
            "choosing": self._choosing(),
            "tools": self._tools(),
            "memory": self._memory(),
            "devices": self._devices(),
            "body": self._body(),
        }

    def close(self) -> None:
        """Take the region probe's hooks off the brain."""
        if self.probe is not None:
            self.probe.remove()
