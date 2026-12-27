"""What it says about how it is: self-report, in words, through its self-model.

A self that can be asked how it is, and answer truly, has to carry its state to its words.
This is that route. Each moment, the default mode's write into speech (``DefaultMode``'s
``speech``: what the self cortex made of the moment, ``Brain.encode``'s ``self_report``) is the
whole prefix Broca's area speaks a short statement about itself from — no workspace to read the
answer off beside it — and the statement is scored against its true, measured state:

=========  ======================  ====================  =================================
attribute  said when true          said when false       true when
=========  ======================  ====================  =================================
hunger     "i am hungry"           "i am not hungry"     its body's energy below 0.5
tired      "i am tired"            "i am rested"         its body's rest below 0.5
unsure     "i am unsure"           "i am sure"           its felt confidence below 0.5
glad       "i am glad"             "i am sad"            its felt valence above 0
company    "i am with someone"     "i am alone"          a person in view (a world only)
=========  ======================  ====================  =================================

``report_loss`` trains it (``LifespanTrainer``'s ``self_report`` objective); ``preference`` reads
it (the lesion study's ``selfreport`` probe, and ``brain/eval/selfhood.py``'s report validity
through ``reported``): for each attribute, how much more likely it finds the statement that it
is so than the one that it is not. Silencing the self cortex or the default mode leaves the
prefix a constant, and the report says nothing about the moment.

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
    ("unsure", "i am unsure", "i am sure"),
    ("glad", "i am glad", "i am sad"),
    ("company", "i am with someone", "i am alone"),
)
ATTRIBUTES: Tuple[str, ...] = tuple(a for a, _, _ in STATEMENTS)
#: The interoceptive channel each attribute is read from, and whether the attribute is the
#: channel low (``-1``) or high (``+1``); ``company`` is the world's, not a channel.
CHANNEL = {"hunger": ("energy", -1), "tired": ("rest", -1), "unsure": ("confidence", -1),
           "glad": ("valence", +1)}


def truths(felt: torch.Tensor, company: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``[B, len(ATTRIBUTES)]`` bool: what is true of each row's felt state ``[B, channels]`` (and,
    given, ``company`` ``[B]``: someone in view); ``company`` False without it."""
    from .interoception import CHANNEL_INDEX, widen

    state = widen(felt).float()
    rows = state.shape[0]
    out = torch.zeros(rows, len(ATTRIBUTES), dtype=torch.bool, device=state.device)
    out[:, ATTRIBUTES.index("hunger")] = state[:, CHANNEL_INDEX["energy"]] < 0.5
    out[:, ATTRIBUTES.index("tired")] = state[:, CHANNEL_INDEX["rest"]] < 0.5
    out[:, ATTRIBUTES.index("unsure")] = state[:, CHANNEL_INDEX["confidence"]] < 0.5
    out[:, ATTRIBUTES.index("glad")] = state[:, CHANNEL_INDEX["valence"]] > 0.0
    if company is not None:
        out[:, ATTRIBUTES.index("company")] = company.reshape(rows).to(state.device).bool()
    return out


def _encoded(tokenizer, texts: Sequence[str], device) -> torch.Tensor:
    tokens = torch.stack([tokenizer.encode(t) for t in texts]).to(device)
    pad = int(getattr(tokenizer, "pad_id", 0))
    length = int(tokens.ne(pad).sum(1).max()) + 1                    # the first PAD ends it
    return tokens[:, :length]


def _log_likelihood(speech, state: torch.Tensor, tokens: torch.Tensor, pad: int,
                    per_token: bool = False) -> torch.Tensor:
    """``[B]``: the log-probability Broca (``speech``) gives each row's ``tokens`` from ``state`` alone
    (no workspace beside it), up to and with the first PAD (the end of the statement); with
    ``per_token``, its mean per token (so a longer statement is not less likely for its length)."""
    logits = speech(state, tokens, context=None)[:, : tokens.shape[1]].float()
    log_p = F.log_softmax(logits, dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    keep = (tokens.eq(pad).cumsum(dim=1) <= 1).float()
    total = (log_p * keep).sum(1)
    return total / keep.sum(1).clamp_min(1.0) if per_token else total


def report_loss(speech, state: torch.Tensor, truth: torch.Tensor, tokenizer,
                available: Optional[Sequence[str]] = None) -> torch.Tensor:
    """Each row says every one of ``available`` (all, by default) about itself, from ``state`` (the
    default mode's write into speech): the true statement's cross-entropy per token (saying it),
    plus the true statement told from the false one — a two-way choice between their per-token
    log-likelihoods (``preference``'s), which is where the state has to make the difference: the
    words both share ("i am") carry most of the cross-entropy and none of the answer. ``truth``
    ``[B, len(ATTRIBUTES)]`` from ``truths``."""
    rows = state.shape[0]
    names = list(available or ATTRIBUTES)
    pad = int(getattr(tokenizer, "pad_id", 0))
    said, told = [], []
    for attribute in names:
        index = ATTRIBUTES.index(attribute)
        _, yes, no = STATEMENTS[index]
        tokens = _encoded(tokenizer, [yes, no], state.device)
        both = tokens.unsqueeze(0).expand(rows, -1, -1).reshape(rows * 2, -1)
        per_token = _log_likelihood(speech, state.repeat_interleave(2, dim=0), both, pad,
                                    per_token=True).reshape(rows, 2)
        true = truth[:, index].to(per_token.device).long()
        rows_index = torch.arange(rows, device=per_token.device)
        said.append(-per_token[rows_index, 1 - true])          # yes is column 0: true -> column 0
        told.append(F.cross_entropy(per_token, 1 - true, reduction="none"))
    return torch.cat(said).mean() + torch.cat(told).mean()


def preference(speech, state: torch.Tensor, tokenizer) -> torch.Tensor:
    """``[B, len(ATTRIBUTES)]``: for each attribute, how much more likely (log-probability per token:
    "i am not hungry" is not less likely for being longer) it finds saying it is so than saying it
    is not, from ``state``."""
    rows = state.shape[0]
    pad = int(getattr(tokenizer, "pad_id", 0))
    out = []
    for _, yes, no in STATEMENTS:
        tokens = _encoded(tokenizer, [yes, no], state.device)
        both = tokens.unsqueeze(0).expand(rows, -1, -1)
        said = _log_likelihood(speech, state.repeat_interleave(2, dim=0), both.reshape(rows * 2, -1), pad,
                               per_token=True)
        said = said.reshape(rows, 2)
        out.append(said[:, 0] - said[:, 1])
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
