"""Agency: modelling the difference its own attention makes.

The cerebellum already contains an action-conditioned world model — about 7.5M
parameters that predict the next state *given what the being does*. The audit found it
unreachable: ``predict_next_interactive`` has no callers anywhere in the repository,
including tests, so those parameters have taken zero gradient for the whole life of the
project while weight decay eroded them.

That is a shame, because it is the piece that makes a self/world boundary possible.
Consider what distinguishes self from world in a system with no body. It cannot be
touch, and it cannot be proprioception. What is left is exactly this: **the parts of
what happens next that depend on what I do.** A film runs the same whether it is
attended to or not; which part of the film enters the workspace does not. Learning to
predict that difference is learning where the boundary is.

The quantity produced here is ``control`` — how much of the next state was attributable
to the being's own attentional choice rather than to the world moving on regardless. It
is computed as a difference between two predictions the world model can already make:

    control = ‖ predict(state, chosen action) − predict(state, no action) ‖

Both come from the same forward model, so ``control`` is free apart from one extra
call, and it is grounded: it is trained by whether the prediction was right, not by any
assumption about agency. If the being's attention genuinely changes what it perceives,
this rises. If it does not, it goes to zero — which is the correct answer, and the
reason the signal is worth having rather than asserting.

``control`` then feeds the affect appraisal, where low control with negative valence is
the configuration a person would call helplessness and high control with rising
learning progress is the one they would call engagement. Naming those is not a claim
that it feels them; it is a note on which corner of the appraisal space they occupy.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class AgencyModel(nn.Module):
    """Predicts the next cognitive state under a chosen action, and without one.

    There is exactly one action-conditioned forward model in the brain, and it is this
    one. The cerebellum carried a second — ``action_conditioned_world_model``, 7.5M
    parameters with no caller anywhere in the repository — which has been deleted
    rather than revived: its output lives in ``model_dim`` and the agency objective
    needs ``memory_dim``, so reviving it would have meant a projection layer to make a
    dead module fit a job it was never shaped for.
    """

    def __init__(self, memory_dim: int, action_dim: int, hidden: int = 512):
        super().__init__()
        self.action_dim = action_dim
        self.action_embedding = nn.Embedding(action_dim + 1, memory_dim)
        # Index action_dim is the null action — "attend to nothing in particular".
        #
        # The WHOLE table is zero-initialized, not merely the null row. With random
        # rows the action-conditioned and null predictions differ purely because their
        # embeddings differ, so an untrained model reports control near 0.75 — it
        # begins life convinced its attention changes everything, which is both false
        # and the precise failure mode that makes a self-report worthless. Starting
        # every action identical makes control exactly zero at initialization, so any
        # agency the being claims has to be learned from actually predicting the world.
        # Gradient still reaches the table through the layer below, so it can learn.
        nn.init.zeros_(self.action_embedding.weight)
        self.null_action = action_dim

        self.forward_model = nn.Sequential(
            nn.Linear(memory_dim * 2, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, memory_dim),
        )

    def predict(self, memory: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Next cognitive state given an action. ``action`` is ``[B]`` of indices."""
        embedded = self.action_embedding(action).to(memory.dtype)
        return self.forward_model(torch.cat([memory, embedded], dim=-1))

    def forward(
        self, memory: torch.Tensor, action: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Predictions with and without the action, and the control signal between."""
        null = torch.full_like(action, self.null_action)
        with_action = self.predict(memory, action)
        without_action = self.predict(memory, null)

        # Normalized so control is comparable across model widths and across a
        # lifetime in which the state's magnitude drifts.
        difference = (with_action - without_action).float()
        scale = without_action.float().norm(dim=-1).clamp_min(1e-6)
        control = (difference.norm(dim=-1) / scale).tanh()
        return {
            "predicted": with_action,
            "counterfactual": without_action,
            "control": control,
        }


def agency_loss(
    outputs: Dict[str, torch.Tensor], actual_next: torch.Tensor
) -> torch.Tensor:
    """Was the prediction right — *both* with the action and without it?

    Training only the action-conditioned path is the trap. The counterfactual head is
    then never scored against anything, its output is arbitrary, and the difference
    between the two — which is the entire control signal — is arbitrary too. Measured:
    a model trained that way reports control near 0.6 on a world where the action
    provably does not matter, i.e. it invents agency it does not have.

    Training both against the same next state fixes it by construction. The null
    prediction becomes "what happens anyway"; the action-conditioned one becomes "what
    happens if I do this". Where the action is irrelevant both converge on the same
    optimal prediction and control falls to zero on its own. Where it is relevant only
    the action-conditioned head can be right, and they separate.

    The label is the state the being actually arrived in one step later, so this is
    self-supervised on every step of every corpus.
    """
    target = actual_next.detach().float()
    return 0.5 * (
        F.smooth_l1_loss(outputs["predicted"].float(), target)
        + F.smooth_l1_loss(outputs["counterfactual"].float(), target)
    )


def realized_control(
    outputs: Dict[str, torch.Tensor], actual_next: torch.Tensor
) -> torch.Tensor:
    """Measured agency: how much knowing the action improved the prediction.

    The honest quantity, available whenever the next state is known. Positive only
    when the action-conditioned prediction genuinely beat the action-free one, so it
    cannot be inflated by a model that merely makes its two heads disagree.

    ``AgencyModel.forward`` returns an *instantaneous* control estimate instead,
    because appraisal needs a number before the next state exists. This is what that
    estimate is checked against in the evaluator; a large gap between them means the
    being's sense of agency has drifted from its actual agency.
    """
    target = actual_next.detach().float()
    with_action = (outputs["predicted"].float() - target).pow(2).mean(dim=-1)
    without_action = (outputs["counterfactual"].float() - target).pow(2).mean(dim=-1)
    gain = (without_action - with_action) / without_action.clamp_min(1e-8)
    return gain.clamp(0.0, 1.0)


def counterfactual_separation(
    predicted: torch.Tensor, counterfactual: torch.Tensor
) -> torch.Tensor:
    """How far apart the two predictions are, as a diagnostic.

    Not a loss — deliberately. Rewarding separation directly would teach the model to
    claim agency it does not have, which is the exact failure mode that makes a
    self-report worthless. Separation has to *emerge* from predicting the world
    correctly, or it means nothing. This is here so the evaluator can watch it, and so
    a collapse to zero is visible rather than silent.
    """
    return (predicted.float() - counterfactual.float()).norm(dim=-1).mean()
