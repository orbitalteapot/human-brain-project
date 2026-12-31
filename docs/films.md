# Watching a film

*Moved here from the README, word for word. The film system is the oldest working part of
the project: a frozen vision tower, a trained projector and a language core that watch a
film, write down each scene, and answer questions about it with timestamps. The life in the
house is described in the [README](../README.md); the brain's own architecture in
[architecture.md](architecture.md).*

Point it at a two-hour film. It watches the whole thing, cuts it into scenes, writes
down what happens in each one, and then answers questions about it — citing the
timestamps it drew the answer from.

```
> What happens after they find the letter?
She burns it in the kitchen stove and tells him it was never there. He leaves
without arguing.
  [temporal] 0:47:12-0:48:30, 0:48:30-0:51:04
```

It runs on one GPU. Inference needs about 4 GB; training the brain from scratch
starts at 6 GB, and a 128 GB Grace Blackwell desktop trains a 3.9B version of it.

---

## Why this shape

A two-hour film sampled at one frame per second is 7,200 frames. A vision tower emits
about 200 tokens per frame, so the naive encoding is **1.4 million tokens** — three
orders of magnitude past any context window, and attention is quadratic, so the real
gap is worse than the ratio suggests.

Every long-video system is therefore a compression argument, and the one here is:

**a scene's pixels become a sentence, and from then on the film lives in memory as
language.**

That is not a workaround forced by context limits. It is the better representation.
*"She hides the letter under the floorboards"* survives compression, retrieval, and
reasoning in a way no pooled visual vector does — and you can read it back and see
exactly what the system believes happened, which is the difference between debugging
a wrong answer and shrugging at one.

```mermaid
flowchart LR
    F[Film] --> D[Decode at 1 fps]
    D --> V[Vision tower<br/>frozen]
    V --> S[Cut into scenes<br/>at visual discontinuity]
    S --> P[Projector<br/>the only trained part]
    P --> C[Language core]
    T[Transcript] --> C
    C -->|writes| M[(Scene descriptions<br/>+ embeddings)]
    M --> CH[Chapters] --> SY[Synopsis]
    Q[Question] --> R{Route}
    R -->|global| SY
    R -->|temporal| M
    R -->|counting| M
    R -->|local| M
    M --> A[Answer + timestamps]
```

**Only the projector is trained.** The vision tower is frozen, the language core is
frozen, and gradients reach a few tens of millions of parameters between them. That
asymmetry is what makes this buildable on one consumer GPU in hours — everything
expensive was paid for by someone else, and the part that has to be yours is cheap.

---

## Watching together: YouTube and anything else, on the house's television

The being watches more than the owner's own films. **YouTube is watched together, never
fetched**: YouTube's Terms of Service forbid downloading its videos and reaching it by automated
means without its permission, so nothing in the house fetches, downloads, scrapes or plays
YouTube by itself. Instead the owner plays what they like in their own browser, on their own PC,
and shares that tab or screen to the house's television, live, as one casts to a television at
home; the being watches what the owner watches, from the sofa. **What the owner shares is the
owner's responsibility** (their account, their choice, the service's terms).

* **The page** is the world's own: `/share` (`world/static/share.html`), behind your join token
  (the owner's admin token, or a visitor's own join token; never a guest). *Watch YouTube
  together*: paste a link, and YouTube's own embedded player (its privacy-enhanced embed,
  `youtube-nocookie.com`) plays it in your browser, for you; then **Share this tab** sends the
  tab's picture (five a second, at most 640 px) and its sound (16 kHz) to the world over its
  WebSocket (`getDisplayMedia`, with `preferCurrentTab` where the browser has it). *Share another
  tab or window* shares anything else. The page's policy lets it frame YouTube's embed alone and
  run its own script alone; no YouTube data passes through the house's code but the live picture
  and sound of your tab.
* **Secure context.** Browsers share a screen only from `https://` (or `http://localhost` on the
  world's own PC). The main machine's door serves the page over TLS at `https://MAIN:8801/share`
  (`./hbp`'s `WORLD_SHARE_PORT`; the console's *Talk* section links it), whether the world runs on
  its own PC or beside the life on one machine; see `docs/first-deployment.md`. On one machine
  the door reaches the world at its own address on the life's network (`.12`,
  `deploy/compose.all.yaml`), from the door's own address there, and the world believes that one
  address's `X-Forwarded-For` (`HBP_TRUSTED_PROXY`): each browser is checked as itself, and a
  request from that address without one is not home. Nothing else is trusted that was not before.
* **Both worlds** take shares: the reference world (`world/server.py`) and the Godot world (its
  door, `net_gate.gd`, serves the same page; `net_server.gd` takes the share; `activities.gd`
  draws its picture on the television's screen and gives it to the watchers).
* **The television** shows it as a source beside films: `Media(source="screen",
  item="shared:<who>", title="Shared screen: <who>")`, `duration` 0 (live), no subtitle: its
  sound stays sound only (a call's voice goes through the speech recogniser, `docs/calls.md`; a
  tab's is a film's dialogue and music, not one person talking). A film that was playing pauses under it. The remote and the
  being cannot change it; it ends when you stop, close the page, or no picture comes for 15 s.
  Its sound is heard as a film's (`world/screen_share.py`, `world/activities.py`).
* **Nothing of it is kept.** The world holds the newest picture in memory while the share is on;
  its frames are never put in the day-frames archive (`docs/data.md`) nor kept as video or
  thumbnails (the being's diary keeps only how much each picture changed, to cut scenes). The
  research record says that a shared screen was watched, who shared it and for how long
  (`shared_screen` rows), never what was on it.

### More than the owner's films: openly licensed films from official sources

`./hbp fetch --videos` (or `python scripts/fetch_videos.py --dest DIR`) takes a small curated set
of public-domain and openly licensed films (CC0, CC BY, public domain: cartoons and films from the
Internet Archive, clips from Wikimedia Commons, NASA footage), asked of each source's official API
and downloaded from its official file host only, into their own folder (the library's
`free-videos/`). Anything whose licence is not clearly one of those is skipped (share-alike,
non-commercial, no-derivatives, unknown, a Commons file with restrictions, a NASA item naming a
copyright). Each film has its record beside it (`Film.mp4.licence.json`: licence, its address,
author, the item's page, the file's address, the API, SHA-256), and the library's catalogue
shows it (`licence`). At most 3 GB (`--max-gb`), `--small` about 400 MB. Subtitles where the
source gives them; otherwise the film waits for speech recognition like any other (`pending`).
The being chooses them by curiosity as it chooses the owner's films (`ActivityChooser`). The
curated identifiers were not checked against the live sources when this was written: one that
no longer answers, or whose licence changed, is skipped and said.

---

**Face to face instead:** a video call through the house's tablet (the owner's camera and
microphone to the being, its eyes and voice back, and its own rings) is `docs/calls.md`; it is
kept no more than a share is.

---

## Your first film

```bash
pip install -r requirements.txt

# 1. Transcripts. Dialogue is what tells the system who is who.
python transcribe.py corpora/video/

# 2. Train the projector — the one piece that must be yours. Hours, not months.
python align.py corpora/video --core open:Qwen/Qwen2.5-7B-Instruct --quantize 4bit

# 3. Watch a film, then ask it anything.
python watch.py film.mp4 --core open:Qwen/Qwen2.5-7B-Instruct --quantize 4bit \
                --projector checkpoints/projector.pt
```

| | |
|---|---|
| Ask without re-watching | `python watch.py --memory memories/film.pt` |
| One question, no prompt | `python watch.py film.mp4 --ask "how does it end?"` |
| Grade it | `python watch.py film.mp4 --eval questions.jsonl` |
| Read its memory | `memories/film.jsonl` — every scene it wrote, in plain text |

Watching a feature film takes a few minutes of GPU time. The memory is saved as it
goes, so an interrupted run is not a lost one.

---

## Choosing a core

Answering questions is *inference*, and inference is cheap. The budget on a 16 GB card:

| | |
|---|---|
| Language core, 14B at 4-bit (NF4) | ~9 GB |
| Vision tower (SigLIP-base, frozen) | ~0.4 GB |
| Projector | ~0.1 GB |
| 32k KV cache under grouped-query attention | ~2 GB |
| Activations, CUDA context, headroom | ~2 GB |
| **Total** | **~13.5 GB of 16** |

At 32 GB the same stack leaves room for a 30B mixture-of-experts core, or a much
longer context on a smaller one.

```bash
--core open:Qwen/Qwen2.5-7B-Instruct --quantize 4bit    # ~5 GB, a good default
--core open:Qwen/Qwen2.5-14B-Instruct --quantize 4bit   # ~9 GB, noticeably better
--core scratch:1b --tokenizer tok.json                  # every weight yours
```

### On borrowing weights

The project began on the principle that nothing is pretrained. That principle produces
an interesting artifact and it does not produce a system that can watch a film and
tell you what happened. The reachable ceiling from scratch on one consumer GPU is a
small, coherent model with no world knowledge to reason with — and answering "why did
she lie to him" is almost entirely world knowledge.

So `--core scratch:1b` is still there, still trains every weight from your own data,
and is still the honest version of the original ambition. It will be markedly worse at
answering. Both are supported deliberately so the two can be **compared on the same
evaluation** rather than argued about:

```bash
python watch.py film.mp4 --core scratch:1b   --eval questions.jsonl
python watch.py film.mp4 --core open:Qwen/Qwen2.5-7B-Instruct --eval questions.jsonl
```

---

## What it measures

The previous design measured word error rate, bits per byte, retrieval R@1, slot
uniformity and effective rank. Every one is a real number and **not one of them moves
when the system gets better or worse at answering questions about a film.** That is
the most expensive kind of missing test: work proceeds for weeks on clean-looking
curves with no way to notice the capability is not arriving.

Four measures now, split because they fail independently and the fix for each differs:

| Measure | What failure means | Needs a language core? |
|---|---|---|
| **Retrieval recall** | The right scene never came back. A memory problem — no better core repairs it | no |
| **Scene ordering** | The timeline is corrupt, so every temporal answer is unreliable | no |
| **Grounding** | It answered without looking at the evidence. Separates "right" from "lucky" | yes |
| **Accuracy** | The answer is wrong | yes |

The first two run on CPU in seconds, so the memory can be checked before a GPU-hour is
spent on generation. That split has already earned itself: on an untrained core the
suite reports 100% retrieval, 100% ordering, 100% grounding and 0% accuracy — which
localizes the fault to the core in one run.

```bash
pytest tests/          # 394 tests, fixtures synthesized — no corpus, no GPU needed
```

Question sets are JSONL:

```json
{"question": "Who found the letter?", "answers": ["Marianne"], "evidence": [37]}
```

---

## Architecture

| Module | Role |
|---|---|
| [`core/model.py`](../brain/core/model.py) | The language core: RMSNorm, **RoPE**, grouped-query attention, SwiGLU |
| [`core/backend.py`](../brain/core/backend.py) | One interface over a scratch core and an open-weights one |
| [`perception/vision.py`](../brain/perception/vision.py) | Frozen image tower — pretrained, or the original object-slot cortex |
| [`perception/scenes.py`](../brain/perception/scenes.py) | Cutting the film at visual discontinuity and dialogue gaps |
| [`perception/projector.py`](../brain/perception/projector.py) | Perceiver resampler + MLP — **the only trained part** |
| [`film/watch.py`](../brain/film/watch.py) | Film → scenes → descriptions → chapters → synopsis |
| [`film/memory.py`](../brain/film/memory.py) | Semantic, temporal and lexical indexes over the scenes |
| [`film/ask.py`](../brain/film/ask.py) | Routing a question to the level of memory that can answer it |
| [`eval/filmqa.py`](../brain/eval/filmqa.py) | The measures above |

Four decisions carry most of the weight.

**RoPE, not absolute positions.** The original encoder used sinusoidal absolute
positions, which bake the training context length into the weights. Rotary positions
are relative, so context can be *extended* after training by scaling the frequency
base. A system reasoning over two hours of film cannot have its horizon fixed at
training time. There is a test asserting the same token pair attends identically at
offset 0 and offset 37 — the property absolute encodings fail.

**Grouped-query attention.** The KV cache is what limits how much film fits in VRAM at
answer time. At 8 query heads per KV head it costs an eighth of what multi-head
attention would.

**Compression twice, at two timescales.** Within a scene, a Perceiver resampler turns
any number of frames into a constant sixteen tokens — *constant*, not proportional, so
a whole film's scenes stay bounded. Across the film, scenes become text. The resampler
carries a temporal position embedding, so "he picks it up and *then* puts it down" is
expressible; without it the latents see a bag of frames and event order is
unrecoverable, which is the single most common failure in long-video question
answering.

**Questions are not one kind of thing.** "What is this film about" answered by
retrieving six scenes produces a plausible answer about the wrong forty seconds. It is
routed to the synopsis instead. "How many times" widens retrieval, because a missed
scene is a wrong number. "What happens after" resolves to a time range first and reads
the scenes in order. The router is keyword-based, which is inspectable, costs nothing,
and reports the branch it took in every answer.

---

## What to actually expect

**With an open-weights core**, on films with a transcript: reliable scene-level recall,
good answers about who did what and when, timestamps you can check, and sensible
handling of "what is this about". It will be weakest on questions that need fine visual
detail the scene description happened not to mention — the description is the
bottleneck, and everything downstream inherits its quality. Read `memories/*.jsonl`
when an answer looks wrong; usually the mistake is visible there.

**With a scratch core**, expect coherent machinery and poor answers, and use the
retrieval and ordering numbers rather than the accuracy number to tell whether the
non-language parts are working.

**It cannot do** anything that needs sub-second visual detail, reliable face
identification across a whole cast, or reading text on screen. Those are separate
capabilities, and claiming them because the pipeline could carry them would be the same
mistake the previous version made.
