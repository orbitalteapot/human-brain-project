# History: where this came from

*Moved here from the README, word for word: the original developmental brain, and why it
changed. How the README used to open is kept at the end.*

## The original developmental brain

Everything from the earlier design still exists and still runs — the fourteen brain
regions, the simulated lifecycle, the object-slot visual cortex, curiosity, sleep
consolidation, the episodic store, the live interface. It is documented in
[docs/developmental-brain.md](developmental-brain.md) and driven by `train.py`,
`run_pipeline.py` and `live.py` as before.

Two pieces of it were not replaced but promoted, because they turned out to be the
right answer to the film problem rather than an ornament on the brain one:

- **Surprise-based event segmentation.** Cutting experience where prediction error
  spikes is exactly how to cut a film into scenes, and it is better than the uniform
  frame sampling most systems use.
- **The episodic store.** Vectors beside the raw text of what happened, searchable and
  persistent — already the right structure for a film's memory. It needed a *timeline*,
  which it now has, because for questions about a film time is most of the answer.

### What changed, and why

| | |
|---|---|
| **Capacity went to the wrong place** | 74% of parameters served perception, motor and homeostatic functions; language got 26%. General answering is expressible only in language |
| **Compute went to the wrong place** | 71% of FLOPs per step reconstructed 112×112 pixels; language got 20% |
| **The corpus could not carry the goal** | Gutenberg alone — ~7B tokens of pre-1928 fiction, no code, mathematics, science or modern fact |
| **Context was 56 words** | 256 bytes for grounded production, and absolute positions meant it could never be extended |
| **~20 objectives, hand-weighted, joint** | Pixel and mel reconstruction carried the top weight; nothing was a proxy for reasoning |
| **Nothing measured the goal** | Fixed: see [What it measures](films.md#what-it-measures) |

Two real bugs were fixed along the way. The developmental clock advanced only on video
steps, so on a reading-stage diet the being aged four to six times slower than the
stage table intended and its hours of reading counted as no experience at all. And
preflight demanded 160 GB of free disk for a `--device cpu` smoke test that downloads
and trains nothing.

---

## How the README used to open

> **🧠 Human Brain Project — a self that develops, and borrows language**
>
> A brain trained on what one person saw and heard across a life, with no motor function
> — vision and hearing in, text out — and a **self** that is measured rather than
> narrated: interoception, affect, confidence in its own answers, a sense of what its
> actions change, and a memory of who it has been.
>
> From the first training step it learns language from an open-weights model, the way a
> child is spoken to from birth. At the end you talk to it, and the self — not the
> borrowed model — decides what happens in each turn: look again, ask you something,
> consult a model, use a tool, recall, or answer. What it learns while talking is kept,
> and it sleeps on what it was told.
>
> ```
> you> what is the capital of norway?
>   [consult(0.41) → report(0.38)]  confidence 0.47 → 0.71
> being> I didn't know, so I asked. Oslo.
> ```
>
> *(The format of a turn, not output from a trained brain: no full run has happened
> yet.)*
