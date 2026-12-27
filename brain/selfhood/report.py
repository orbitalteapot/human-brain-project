"""What it says about how it is: self-report, in words, through its self-model.

A self that can be asked how it is, and answer truly, has to carry its state to its words.
This is that route. Each moment, the default mode's write into speech (``DefaultMode``'s
``speech``: what the self cortex made of the moment, with the insula's feeling and the felt
state it carries read beside it), and beside it on a token of its own its read of the felt
state's channels against how it usually feels (``DefaultMode``'s ``report``; ``Brain.encode``'s
``self_report``), are the whole prefix Broca's area speaks a short statement about itself from —
no workspace to read the answer off beside it — and the statement is scored against its true,
measured state:

=========  ======================  ====================  =================================
attribute  said when true          said when false       true when
=========  ======================  ====================  =================================
hunger     "i am hungry"           "i am not hungry"     its body's energy below 0.5
tired      "i am tired"            "i am rested"         its body's rest below 0.5
unsure     "i am unsure"           "i am certain"        its felt confidence below how sure
                                                         it usually is (0.5 when unknown)
glad       "i am glad"             "i am sad"            its felt valence above 0
company    "i am with someone"     "i am alone"          a person in view (a world only)
=========  ======================  ====================  =================================

**Each answer is its own choice.** After "i am " every statement begins with a letter no other
statement begins with, so the next letter Broca's area finds likely is a choice about one
attribute only. "i am sure" and "i am sad" once began alike: the letter that said "sad" also
said "sure", and the choice between "ure" and "ad" after it was about two attributes at once,
so learning to say "sad" taught it to say "unsure" (``tests/test_objectives.py``).

**Unsure is against its own usual.** Its felt confidence is its metacognition's chance that its
answer is right, and in the study's lived stretches that sat below 0.5 in 99% of reports: a
label true nearly always teaches nothing. Being unsure is, as being surprised is for the monitor,
being less sure than it usually is: below the value its felt confidence has lately been above as
often as below, in the lived moments it says how it is in (``InteroceptiveMonitor.usual``).

``report_loss`` trains it (``LifespanTrainer``'s ``self_report`` objective: the true statement
told from the false one, in each lived step's last window and in its cue-conflict moment, where
each row was given a felt state each channel of which is from a moment of its life drawn on its
own (``LivedStates``), with its own scene and words, so that only the felt state answers and no
channel for another); ``preference`` reads it (the lesion study's ``selfreport`` probe, and
``brain/eval/selfhood.py``'s report validity through ``reported``): for each attribute, how much
more likely it finds the statement that it is so than the one that it is not. Silencing the
default mode leaves the prefix a constant, and silencing the insula the felt state it reads:
either way the report says nothing about the moment.

The idea is the experiment's anti-confabulation test (``report_validity``): a report is worth
something only if it tracks the measured state better than the same words track someone
else's state. Speaking from the self-model, not from a language model's prior, is what can
make it do so (Kelley et al. 2002 and Northoff et al. 2006 on the medial prefrontal cortex in
self-referential report).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

#: ``(attribute, said when true, said when false)``.
STATEMENTS: Tuple[Tuple[str, str, str], ...] = (
    ("hunger", "i am hungry", "i am not hungry"),
    ("tired", "i am tired", "i am rested"),
    ("unsure", "i am unsure", "i am certain"),
    ("glad", "i am glad", "i am sad"),
    ("company", "i am with someone", "i am alone"),
)
ATTRIBUTES: Tuple[str, ...] = tuple(a for a, _, _ in STATEMENTS)
#: The interoceptive channel each attribute is read from, and whether the attribute is the
#: channel low (``-1``) or high (``+1``); ``company`` is the world's, not a channel.
CHANNEL = {"hunger": ("energy", -1), "tired": ("rest", -1), "unsure": ("confidence", -1),
           "glad": ("valence", +1)}


def truths(felt: torch.Tensor, company: Optional[torch.Tensor] = None,
           usual: Optional[float] = None) -> torch.Tensor:
    """``[B, len(ATTRIBUTES)]`` bool: what is true of each row's felt state ``[B, channels]`` (and,
    given, ``company`` ``[B]``: someone in view); ``company`` False without it. ``usual``: how sure
    it usually is (``InteroceptiveMonitor.usual("confidence")``); unsure is below it, below 0.5
    when it is not known."""
    from .interoception import CHANNEL_INDEX, widen

    state = widen(felt).float()
    rows = state.shape[0]
    out = torch.zeros(rows, len(ATTRIBUTES), dtype=torch.bool, device=state.device)
    out[:, ATTRIBUTES.index("hunger")] = state[:, CHANNEL_INDEX["energy"]] < 0.5
    out[:, ATTRIBUTES.index("tired")] = state[:, CHANNEL_INDEX["rest"]] < 0.5
    out[:, ATTRIBUTES.index("unsure")] = state[:, CHANNEL_INDEX["confidence"]] < (0.5 if usual is None
                                                                                 else float(usual))
    out[:, ATTRIBUTES.index("glad")] = state[:, CHANNEL_INDEX["valence"]] > 0.0
    if company is not None:
        out[:, ATTRIBUTES.index("company")] = company.reshape(rows).to(state.device).bool()
    return out


def _encoded(tokenizer, texts: Sequence[str], device) -> torch.Tensor:
    tokens = torch.stack([tokenizer.encode(t) for t in texts]).to(device)
    pad = int(getattr(tokenizer, "pad_id", 0))
    length = int(tokens.ne(pad).sum(1).max()) + 1                    # the first PAD ends it
    return tokens[:, :length]


def _log_likelihood(speech, state: torch.Tensor, tokens: torch.Tensor, pad: int) -> torch.Tensor:
    """``[B]``: the log-probability Broca (``speech``) gives each row's ``tokens`` from ``state`` alone
    (no workspace beside it), up to and with the first PAD (the end of the statement). Summed, not
    averaged per token: the two statements' shared start ("i am ") then cancels exactly between
    them, and what tells them apart is where they differ. (Averaged, the shared start counted
    with different weights in each and drowned the difference: a report trained so, on the probe's
    own kind of states, stayed at chance.)"""
    logits = speech(state, tokens, context=None)[:, : tokens.shape[1]].float()
    log_p = F.log_softmax(logits, dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    keep = (tokens.eq(pad).cumsum(dim=1) <= 1).float()
    return (log_p * keep).sum(1)


def report_loss(speech, state: torch.Tensor, truth: torch.Tensor, tokenizer,
                available: Optional[Sequence[str]] = None,
                shares: Optional[Dict[str, float]] = None) -> torch.Tensor:
    """Each row says every one of ``available`` (all, by default) about itself, from ``state`` (the
    default mode's write into speech, ``[B, D]`` or ``[B, K, D]``): the true statement told from
    the false one, a two-way choice between their log-likelihoods (``preference``'s). Not the true
    statement's cross-entropy as well: the words the two share ("i am") carried most of that and
    none of the answer, and teaching Broca's area to say "i am ..." was 0.77 of the whole update
    (its norm 8.2, the next objective's 4.5). ``truth`` ``[B, len(ATTRIBUTES)]`` from ``truths``.

    ``shares``: how often each attribute has been true where it is said (``ReportShares``). Each
    row then counts by how rare its answer is, so that over a life saying it truly when it is so
    weighs as much as saying it truly when it is not: in the study's lived stretches hunger was
    true in a fifth of the reports and tiredness in a quarter (in none of the first 140 rounds),
    and a report that learnt "never" was right three times in four."""
    rows = state.shape[0]
    names = list(available or ATTRIBUTES)
    pad = int(getattr(tokenizer, "pad_id", 0))
    told = []
    for attribute in names:
        index = ATTRIBUTES.index(attribute)
        _, yes, no = STATEMENTS[index]
        tokens = _encoded(tokenizer, [yes, no], state.device)
        # Each statement over the rows on its own, not the two side by side: a step's rows are what
        # it was cut to fit (a night step that does not fit trains in halves), and twice as many
        # rows in Broca's area at once would not fit where the rows do.
        likelihood = torch.stack([_log_likelihood(speech, state, said.unsqueeze(0).expand(rows, -1), pad)
                                  for said in tokens], dim=1)
        true = truth[:, index].to(likelihood.device).long()
        # Per token where they differ: summed over the ten or so tokens after "i am ", the two
        # likelihoods drift nats apart, and a two-way choice between them saturates with a
        # gradient ten times a per-token one (at weight 0.2 it was 0.65 of the whole update).
        said = F.cross_entropy(likelihood / _differing(tokens, pad), 1 - true, reduction="none")
        if shares is not None and attribute in shares:
            said = said * balanced(true, shares[attribute]).to(said.device)
        told.append(said)
    return torch.cat(told).mean()


#: The rarest an answer is taken to be when it is weighed (``balanced``): rarer answers count at
#: most ``1 / (2 * RAREST)`` times, so a first hungry moment after many fed ones does not swamp a step.
RAREST = 0.1


def balanced(true: torch.Tensor, share: float) -> torch.Tensor:
    """``[B]``: each row's weight when its attribute has been true ``share`` of the time: ``0.5 /
    share`` where it is true, ``0.5 / (1 - share)`` where not (``share`` held within ``RAREST`` of
    0 and 1), which is 1 on average over rows drawn at that share."""
    share = min(max(float(share), RAREST), 1.0 - RAREST)
    return torch.where(true.bool(), 0.5 / share, 0.5 / (1.0 - share)).float()


class ReportShares:
    """How often each attribute has been true where the report is trained: a running mean per
    attribute over the steps that said it (starting at one half), for ``report_loss``'s
    ``shares``."""

    def __init__(self, momentum: float = 0.99):
        self.momentum = momentum
        self.shares: Dict[str, float] = {}

    def update(self, truth: torch.Tensor, available: Optional[Sequence[str]] = None) -> Dict[str, float]:
        """Take one step's ``truth`` ``[B, len(ATTRIBUTES)]`` in (the ``available`` attributes); the
        shares as they were before it, so no step is weighed by itself."""
        before = dict(self.shares)
        for attribute in (available or ATTRIBUTES):
            seen = float(truth[:, ATTRIBUTES.index(attribute)].float().mean())
            last = self.shares.get(attribute, 0.5)
            self.shares[attribute] = self.momentum * last + (1.0 - self.momentum) * seen
        return {a: before.get(a, 0.5) for a in (available or ATTRIBUTES)}


def _differing(tokens: torch.Tensor, pad: int) -> float:
    """How many tokens two statements ``[2, L]`` have after their shared start, the longer's, up to
    and with its end (its first PAD)."""
    ends = [int((row.eq(pad).cumsum(0) <= 1).sum()) for row in tokens]
    shared = 0
    while shared < min(ends) and int(tokens[0, shared]) == int(tokens[1, shared]):
        shared += 1
    return float(max(max(ends) - shared, 1))


def preference(speech, state: torch.Tensor, tokenizer) -> torch.Tensor:
    """``[B, len(ATTRIBUTES)]``: for each attribute, how much more likely (log-probability) it finds
    saying it is so than saying it is not, from ``state`` (``[B, D]`` or ``[B, K, D]``)."""
    rows = state.shape[0]
    pad = int(getattr(tokenizer, "pad_id", 0))
    out = []
    for _, yes, no in STATEMENTS:
        tokens = _encoded(tokenizer, [yes, no], state.device)
        said = [_log_likelihood(speech, state, statement.unsqueeze(0).expand(rows, -1), pad) for statement in tokens]
        out.append(said[0] - said[1])
    return torch.stack(out, dim=-1)


def reported(speech, state: torch.Tensor, tokenizer) -> List[Dict[str, float]]:
    """Per row, what it reports of each interoceptive channel ``CHANNEL`` names, on the channel's own
    direction (higher: more of the channel), for ``brain/eval/selfhood.py``'s report validity."""
    with torch.no_grad():
        prefer = preference(speech, state, tokenizer).float()
    out: List[Dict[str, float]] = []
    for row in range(prefer.shape[0]):
        values = {}
        for attribute, (channel, sign) in CHANNEL.items():
            values[channel] = float(sign * prefer[row, ATTRIBUTES.index(attribute)])
        out.append(values)
    return out


def report_probes(speech, state: torch.Tensor, felt: torch.Tensor, tokenizer) -> list:
    """``brain/eval/selfhood.py``'s ``ReportProbe``s for these moments: each row's measured felt state
    (``felt`` ``[B, channels]``) beside what it reports of it (``reported``), for ``report_validity``
    with ``channels=tuple(c for c, _ in CHANNEL.values())``: whether what it says tracks how it is
    better than the same words track another moment's state."""
    from ..eval.selfhood import ReportProbe
    from .interoception import InteroceptiveState

    said = reported(speech, state, tokenizer)
    return [ReportProbe(measured=InteroceptiveState.from_tensor(felt[row].detach().float().cpu()),
                        reported=said[row]) for row in range(felt.shape[0])]


#: The channels report validity scores it on.
REPORTED_CHANNELS: Tuple[str, ...] = tuple(channel for channel, _ in CHANNEL.values())


class LivedStates:
    """The felt states it has said how it is in, a uniform sample over its life (a reservoir,
    Vitter 1985), for the cue-conflict moment (``LifespanTrainer._crossed``): there each row is
    given a felt state with each channel from a moment of its life drawn on its own.

    Why not the other rows' states, as before: a step's rows are six beings at one moment, so
    their valence and their confidence are one value (the self-loop's), how hungry or tired they
    are changes slowly, and in a step nobody may be hungry at all. Drawn from its whole life and
    channel by channel, the states it is asked about come in every combination it has felt each
    channel in, and no channel can answer for another (glad for not hungry, as in the lived
    stretches; the probe's states are drawn each channel on its own too)."""

    #: How many it keeps, and how many before it gives any (fewer: the other rows, as before).
    SIZE = 2048
    LEAST = 64

    def __init__(self, seed: int = 0):
        self.kept: Optional[torch.Tensor] = None
        self.seen = 0
        self.random = torch.Generator().manual_seed(int(seed))

    def __len__(self) -> int:
        return 0 if self.kept is None else min(self.seen, self.SIZE)

    def add(self, felt: torch.Tensor) -> None:
        """Keep the rows of ``felt`` ``[B, channels]`` (widened), each as a reservoir keeps one."""
        from .interoception import widen

        felt = widen(felt.detach().float()).cpu()
        if self.kept is None:
            self.kept = torch.zeros(self.SIZE, felt.shape[1])
        for row in felt:
            if self.seen < self.SIZE:
                self.kept[self.seen] = row
            else:
                slot = int(torch.randint(self.seen + 1, (1,), generator=self.random))
                if slot < self.SIZE:
                    self.kept[slot] = row
            self.seen += 1

    def draw(self, rows: int) -> Optional[torch.Tensor]:
        """``[rows, channels]``: each channel of each row from a kept state drawn on its own; None
        while fewer than ``LEAST`` are kept."""
        count = len(self)
        if count < self.LEAST:
            return None
        which = torch.randint(count, (rows, self.kept.shape[1]), generator=self.random)
        return self.kept[:count].gather(0, which)
