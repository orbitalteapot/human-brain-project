# Issues found while deploying on one Windows PC with an RTX 5080

**Tested:** commit `d44355c` (master), 29 December 2026. `./hbp setup all --gpu --preset small-donor` on one PC:
Windows 11, Docker Desktop 4.102 (Engine 29.10), Core Ultra 9 275HX, 64 GB RAM (31 GB of it Docker's),
RTX 5080 Laptop 16 GB. `./hbp` ran inside a privileged Ubuntu container with a Docker engine of its own, so that
ports and networks could not clash with other stacks.

**Fix tested** means the change runs in this deployment. The changes are on this branch.

| # | Issue | Effect | Fix |
|---|---|---|---|
| 1 | Pinning any part to the CPU takes the GPU from the brain | Brain runs on the CPU, no error | tested |
| 2 | A brain with inherited language cannot be born on a GPU | Crash loop | tested |
| 3 | On a PC, the night's budget reserves memory as on a DGX Spark | Nights would never train | in the patch, checked; fix tested |
| 4 | The night's budget does not count the senses on the same card | Risk of running out of GPU memory | fix tested: every part on the card counted |
| 5 | `fit` counts parts on the card that could run elsewhere | Says no talking brain fits, though one runs | fixed (tests) |
| 6 | The household's model server can use 8 GB more RAM than planned | RAM runs out | tested |
| 7 | The person-runner crash-loops: `No module named 'world'` | No household members | tested |
| 8 | The person-runner restarts for ever when nobody has a model | Restart loop | fixed (tests) |
| 9 | `./hbp check` calls a crash-looping service healthy | Faults are hidden | fixed (tests) |
| 10 | `./hbp fit` stalls when it may use every core | More than 5 minutes instead of 35 s | fixed (tests) |
| 11 | The http-to-https redirect loses a remapped port | Browser lands on another program | tested |
| 12 | The ports of the pages cannot be chosen | Clash with other programs on 8080 | fixed (tests) |
| 13 | The repository cannot be cloned on Windows | No files | fixed (tests) |
| 14 | The only text corpus is all of Project Gutenberg, about 15 GB | Nights fail on small setups | fixed (tests) |
| 15 | The placement plan can put the advisor where it does not fit | RAM overcommitted | fixed (tests) |
| 16 | The brain map never shows dopamine or acetylcholine | Shown as not measured | tested |
| 17 | A young life with inherited language answers in gibberish: its speech never gets the words said to it | It cannot talk | tested, cause found |
| 18 | Growing up leaves its memory on the card | 16.0 of 16.3 GB used until a restart | fix tested (on the CPU; not yet on a card) |
| 19 | A visitor cannot open the front door from close enough to reach it | The owner cannot get into the house | tested |
| 20 | Nothing keeps a young body from walking into the same wall again | Pain at 0.6 or more for 28% of its time, four welfare alerts | tested in the reference world |
| 21 | The caregiver's hand walks blindly into walls and never opens a door | A guided body is in pain almost all the time, and stays in one room | tested |
| 22 | A short infancy teaches almost nothing: the learning rate is still warming up | Random movement and speech | fix tested |
| 23 | `./hbp update --dirty` conflicts with its own earlier dirty builds | An update is refused and a self-change is blamed | fixed (tests) |
| 24 | Inherited speech mixes scripts | Chinese, Korean and Cyrillic letters in an English house | tested |
| 25 | The world draws at full speed with nobody in it | Five processor cores used by an empty house | tested; `hbp` half fixed (tests) |
| 26 | A new life on kept settings loses its sight and hearing | Training pauses for ever, with no hint how to pair again | fixed (tests) |
| 27 | A life talks all the time and answers with stock sentences | Nobody can answer it, and "I'm not sure I understand" is common | in the code, not yet heard live |
| 28 | The designed house is bare, and its bedroom and kitchen have no windows | Looks unreal | furnished; windows open |
| 29 | The life's page answers "502 Bad Gateway" for hours while it grows up | Looks broken | tested; a service now (tests) |
| 30 | The night after an accelerated day teaches almost nothing | About 5 minutes a day spent for little | cause found, fix tested |

## GPU and memory

### 1. Pinning any part to the CPU takes the GPU from the brain

- **Symptom:** the plan says `brain: card 0, resident`, but the life logs `CPU (24 cores)` and its container has no GPU. Nothing reports an error.
- **Cause:** `card_pins()` in `brain/placement.py` skips the brain unless its mode is `offload`. If any other part is pinned, `compose.cards.yaml` replaces both `compose.gpu.yaml` and `compose.life-gpu.yaml`, so nothing gives the life its card.
- **Reproduce:** `./hbp setup all --gpu`, `./hbp place world <machine>:cpu`, `./hbp up`, then `docker inspect hbp-life-1 --format '{{json .HostConfig.DeviceRequests}}'` prints `null`.
- **Fix tested:** also pin a `resident` brain that has a card number.
- **Also suggested:** `./hbp check` should fail when the plan puts the brain on a card and the life has none.

### 2. A brain with inherited language cannot be born on a GPU

- **Symptom:** `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!` from `graft` in `brain/regions/donor.py`. The life restarts and fails again.
- **Cause:** the donor's embedding is on the CPU and is converted only to the table's dtype, not moved to its device. The same applies to the untied head.
- **Reproduce:** start a new life with `--preset small-donor` resident on a CUDA card.
- **Fix tested:** `.to(table)` and `.to(speaking.head.weight)` in place of `.to(….dtype)`.

### 3. On a PC, the night's budget reserves memory as on a DGX Spark

- **Cause:** `on_the_spark()` in `brain/growth/budget.py` returns true whenever `/etc/hbp/life.env` is mounted, which it is in every life's container. The exception covers only brains held in RAM. A brain resident on a PC's card then has the Spark's 21 GB (system, containers, runtime, page cache) subtracted from the card's 17 GB.
- **Effect:** nothing is left for training, so every real-time night would rest. Found by reading the code, not from a log.
- **Fix in the patch:** return false for a GPU with memory of its own (`gpu` and not `unified`). The budget's tests pass with it.
- **Checked:** right. The Spark's headroom is for its one pool of memory (its system, containers, runtime and page cache); a card with memory of its own holds none of it, and is budgeted with its own reserve. A Spark's GB10 reports itself integrated, so it is still the Spark. Tested with the life's settings mounted (`tests/test_growth_budget.py`).

### 4. The night's budget does not count the senses on the same card

- **Cause:** `HBP_NEIGHBOURS_GB` exists for this, but `./hbp` never sets it. The night plans as if the brain had the card to itself.
- **Fix in the patch:** `cards_overlay()` sets 3.9 GB (`fit`'s own figure) when the senses share the brain's card. A general fix should add up every part on that card.
- **Fix tested:** `brain/placement.py`'s `card_neighbours` adds up every part the plan puts on the brain's card, by `fit`'s own figures: the world 6.0, the senses 3.9, the speech recogniser 2.7, the household's models 4.0, a teacher host (11.2 for small-donor's; by night in the senses' place, the larger of the two), the advisor's and its night teacher's layers. `./hbp` writes the sum into the life's `life.env` (`HBP_NEIGHBOURS_GB`, through `life_memory_env`, which it already called); the fixed 3.9 GB is gone from the cards file, where it would have won over it.

### 5. `fit` counts parts on the card that could run elsewhere

- **Symptom:** for this PC, `fit` says `small-donor` needs 34 GB by day of 17 and that "nothing that understands language fits".
- **Cause:** about 24 of the 34 GB are other parts it places on the brain's card: teacher 11.2, world 6.0, senses 3.9, speech recogniser 2.7. The brain itself is about 10 GB.
- **What worked:** `small-donor` resident on the card with the senses beside it, no teacher, and the world, speech recogniser and household models on the CPU.
- **Suggested fix:** before rejecting a size, move the other parts to the CPU or leave out the optional teacher, and say what was moved.
- **Fixed:** `brain/growth/fit.py` `relieved`: before a size is rejected the teacher is left out, the speech recogniser and the world move to the CPU, and (only for a brain that could not live by day otherwise) the senses; the optional parts are left out where the RAM does not hold them; the machine's RAM is counted beside the card; each row and the verdict say what moved, and `--apply` writes that placement. For this PC (31 GB): `12gb` resident, whole; `small-donor` lives by day beside the senses, its nights resting by today's night plan. `test_fit`.
- **Related:** in `plan_night()`, a card with *more* room can train *less*. With nothing beside the brain, the plan was 1 of 12 workspace layers. With 1.5 GB taken, it was 4 of 12 and 5 of 28 language layers, because language layers only take turns when no workspace layer fits otherwise.
- **Night half fixed and tested:** the night takes, of every split between workspace and language layers that fits, the one under which every layer has trained within the fewest nights (`partial.Costs.best`). The same card now trains 7 of 12 and 17 of 28 with nothing beside the brain, and 3 of 12 and 7 of 28 with 1.5 GB taken; across 0 to 4 GB taken it never trains less for more room. Where nothing fits beside the rest of the brain training, even at one row a step, only the smallest useful part trains (the rest frozen too), in turns, and says so: a night on a PC with little memory no longer rests for ever.

### 6. The household's model server can use 8 GB more RAM than planned

- **Symptom:** `people-models` grew from 3.5 to 10.5 GB in about five minutes. The docs count 3.4 GB.
- **Cause:** llama.cpp's server keeps old prompts in RAM, up to 8 GiB by default. `deploy/compose.people-models.yaml` does not set a limit.
- **Fix tested:** `--cache-ram 512`. Check whether the advisor's server needs the same.

## Services

### 7. The person-runner crash-loops: `No module named 'world'`

- **Cause:** the `people)` case in `deploy/container/entry.sh` runs `cd /srv/hbp/people` before `python -m world.people_host`, and the code is in `/opt/hbp/code`.
- **Reproduce:** `./hbp setup all`, `./hbp up`, `./hbp logs people`.
- **Fix tested:** `export PYTHONPATH=/opt/hbp/code` after the `cd`.

### 8. The person-runner restarts for ever when nobody has a model

- **Symptom:** `No one to host: give people a 'mind' in the household file, or a default --mind.`, then exit and restart without end.
- **Suggested fix:** wait quietly, as `people-models` does while its model is missing, or leave the profile out when no mind is configured.
- **Fixed:** `world/people_host.py --wait` (compose gives 300 s): said once, waits, reads the household again. `test_people_host`.

### 9. `./hbp check` calls a crash-looping service healthy

- **Symptom:** `[ ok ] people: running` after 11 restarts. `./hbp status` did report it.
- **Suggested fix:** use the restart count and the `Restarting` state, as `status` does.
- **Fixed:** `service_health` in `hbp`. `test_hbp`.

### 10. `./hbp fit` stalls when it may use every core

- **Symptom:** it says "about half a minute" but had not finished after three minutes on 24 threads with no life running, and after five with one.
- **Workaround tested:** with `OMP_NUM_THREADS=5`, three counts side by side finished in 34 seconds.
- **Suggested fix:** set a thread limit for the count. A stack trace showed time spent initialising weights in `kaiming_uniform_`, so building on the meta device may also help.
- **Fixed:** the count runs on one thread (`fit.COUNT_THREADS`, and `OMP_NUM_THREADS=1` for its process): one FLOP measurement took 9.4 s on 4 threads and 0.8 s on one here. Each config's FLOPs are measured once for both ways (`modalities._counted_as`), and the meta brain's counts once a config (`budget._META_COUNTS`). The FLOP count runs real small brains (widths 128, 256): it cannot run on the meta device (`torch.unique` in `brain/regions/borrowed.py` has no meta kernel); the brains the budget counts already are on it. The owner's PC's count: 32 s on a shared 4-core machine at a load of 11.

## Setup

### 11. The http-to-https redirect loses a remapped port

- **Symptom:** with 8080 published as 18080, `http://localhost:18080/mind` redirects to `https://localhost:8080/mind`.
- **Cause:** `tls_lines()` in `hbp` uses `$host:$server_port`.
- **Fix tested:** `https://$http_host$request_uri`.

### 12. The ports of the pages cannot be chosen

- **Symptom:** the door always listens on 8080, 8090 and 8070 on the host's network, and cannot start if another program has one of them.
- **Suggested fix:** settings in `hbp.json` and options in `./hbp setup`.
- **Fixed:** `./hbp setup --console-port --life-port --research-port` (hbp.json `ports`), carried to the door, the console, `console url`, `visit`, check and the docs. `test_deploy_safety`.

### 13. The repository cannot be cloned on Windows

- **Symptom:** `error: invalid path 'brain/distributed/aux.py'`, and no files are written.
- **Cause:** `AUX` is a reserved device name on Windows.
- **Workaround tested:** `git -c core.protectNTFS=false reset --hard HEAD`.
- **Suggested fix:** rename the module, and add a test that refuses reserved names.
- **Fixed:** `brain/distributed/auxbrain.py`; `tests/test_windows_names.py`.

### 14. The only text corpus is all of Project Gutenberg, about 15 GB

- **Symptom:** nights stop with `no ordinary text under corpora` until there are books. The documented no-GPU recipe skips `fetch`, so its nights fail this way.
- **Workaround tested:** five public-domain books (3.2 MB) as `.txt` files in `corpora/text`.
- **Suggested fix:** a small choice, for example `./hbp fetch --books small`.
- **Fixed:** `./hbp fetch --books small` (nine Gutenberg books, ~4 MB, from its own site) and `--only-books`; the no-GPU recipe uses both. `test_hbp`.

### 15. The placement plan can put the advisor where it does not fit

- **Symptom:** without a GPU, on 31 GB of RAM, `./hbp place` put the 22.4 GB advisor beside the brain, world, speech recogniser and household models. With the GPU in the plan it was left out correctly.
- **Suggested fix:** the same check in both cases, or a smaller advisor model.
- **Fixed:** one room check with or without a card (a brain held in RAM counted beside it), and fit leaves it out of a brain's count where that brain does not fit beside it, said with why. The code has no smaller advisor that would help a small PC (the dense 27B is slower and still ~17 GB). `test_fit`.

## The life's page and speech

### 16. The brain map never shows dopamine or acetylcholine

- **Symptom:** `/api/mind` lists activity for every region except `vta` and `basal_forebrain`.
- **Cause:** `RegionProbe` in `brain/interface/mindview.py` uses forward hooks. The brain asks these two through `level()` and similar methods, so the hooks never run.
- **Fix tested:** also listen to `level()`. Both now show values and no region is missing.

### 17. A young life with inherited language answers in gibberish: its speech never gets the words said to it

- **Symptom:** a new `small-donor` life answered most questions with random words or endless repetition.
- **Cause 1:** replies (`Mind._own_voice`, `InteractionSession.respond`) and spontaneous words (`life.words`) are generated from the brain's state alone. The words it heard are not given to the speech region as text.
- **Cause 2:** that state enters speech through `state_proj` and `context_proj`, which are untrained at birth, at the full scale of a word's embedding. With 76 workspace tokens before every utterance, this works as noise.
- **Evidence:** the same speech weights, with random vectors in place of the brain's state:

| Input to speech | "Hello! How are you today?" | "What is the capital of France?" |
|---|---|---|
| State only, as now | `whannoofinnytunne. 2,785 words0:31` | `ies. R.h..h.HH...y.y.y.c c a l e o` |
| Words and full state | `c e Do you remember that time I mentioned …` | `The capital of France is **Paris**.` |
| Words, state at 5% | `I am feeling a bit tired.` | `The capital of France is Paris.` |

- **Fix tested:** `brain/agency/talk.py` gives inherited speech the moment as text: its posture, what it sees, how it feels, the recent talk and what was said. One line is one turn. `graft` now starts the state at 5% (`PREFIX_GAIN`), as a learned weight, so training can raise it. Speech grown from bytes is unchanged.
- **Result:** short, relevant answers to most of ten questions, such as its own name and "I see a door and some light at the top." Some were wrong: it said it was hungry when it was not.
- **To decide:** the comments in `Mind._reply` say the voice should never be given what was said to it. This fix does that for the being's own inherited speech, not for a borrowed voice. After a thought, inherited speech now answers from the talk and does not continue the thought.
- **Existing lives:** their saved `language_production.prefix_norm.weight` must be scaled once. A new graft does not change it.
- **Also in the patch:** a repetition penalty and a block on repeated runs of three tokens, for inherited speech only.

### 18. Growing up leaves its memory on the card

- **Symptom:** after the accelerated days the card stayed at 16.0 of 16.3 GB while living. After `docker restart hbp-life-1` it used 13.2 GB.
- **Likely cause:** the trainer's memory stays with PyTorch's allocator in the same process.
- **Suggested fix:** free the trainer and call `torch.cuda.empty_cache()` before real time starts, or start living in a new process.
- **Fix tested:** `run_life.release_infancy`, between the last accelerated day and real time: what growing up made is collected and the card's cached blocks are given back to the driver; the log says what the card holds before and after. On the CPU, the infancy's trainer and its optimizer are gone when real time starts (`tests/test_growing_up.py`). Not yet measured on a card.

## The visit window

### 19. A visitor cannot open the front door from close enough to reach it

- **Symptom:** standing 27 cm from the unlocked front door and looking straight at it, E does nothing or answers "it is too far to reach".
- **Cause:** `_aimed()` in `world/realistic/scripts/visit.gd` compares the line of sight with the door's middle, 1 m above the floor, and allows 12 degrees. Within reach (1.1 m) the middle is 45 to 80 degrees below a level look. From further back the door can be selected but not reached. `_aimed()` also looks through walls: from that spot, looking 20 degrees down selects the study door.
- **Fix tested:** a door counts wherever on it the crosshair is, and a shut door hides what is behind it. In a separate world, the old window could not open the door from that spot. The new one opened it and walked in.
- **Still open:** walls do not hide things from E, only shut doors do.

## The young body

### 20. Nothing keeps a young body from walking into the same wall again

- **Symptom:** in its first 23 minutes in the realistic world a life bumped into things 69 times and fell twice. Its pain was 0.6 or more for 28% of the time, and the welfare monitor raised four alerts.
- **Cause:** an untrained motor cortex moves almost at random (its verbs were spread evenly). A knock counts once per contact, and random movement keeps breaking and remaking contact with the same wall.
- **Fix tested:** `brain/embodiment/reflex.py`, a withdrawal reflex. On a knock the body steps back, does not walk on into that place for 30 seconds, and moves more slowly in pain. The pain is still felt. The step back is shown to the brain as the caregiver's actions are. A walk held back is credited to nobody.
- **Result in the reference world**, four runs of 20 minutes each, moving at random:

| | Knocks a minute | Mean pain | Time at pain 0.6 or more | Metres walked a minute |
|---|---|---|---|---|
| Without the reflex | 15.2 | 0.85 | 93% | 19.9 |
| With the reflex | 2.5 | 0.40 | 1% | 20.6 |

- **Result in the realistic world:** 5 knocks in 2.4 minutes (2.1 a minute, against 3.0 before), mean pain 0.17 against 0.38, and no time at 0.6 or more. This is a short sample.
- **Since, instincts from birth** (`brain/regions/instincts.py`, [brain-anatomy.md](brain-anatomy.md#instincts-from-birth)): the reflex is now the brainstem's withdrawal, one of four innate circuits (with orienting, startle and seeking) that push on the motor cortex's choice from birth and fade with age. Its strength is its gain at the body's age: full in infancy, 0.3 of it in adulthood, tuned by day and kept or let go at night; its step back is added to what the body was about to do rather than replacing it. In the reference world a newborn with it is knocked 6 times in 600 ticks, 25 without (`tests/test_instincts.py`). Not yet measured in the realistic world.

### 21. The caregiver's hand walks blindly into walls

- **Symptom:** a body guided all the time by `caregiver.guide` in the reference world bumped into things 55 times a minute, with a mean pain of 0.98.
- **Cause:** with no need to meet, `_guide` walks forward and turns at random, and does not react to `you bumped into …`.
- **Effect:** the accelerated days teach the being to walk like this, and `--live-guidance` would hurt it more.
- **Fix tested:** the reflex above also acts on guided movement: 3.9 knocks a minute, mean pain 0.51. 
- **Cause fixed:** a new `caregiver.Hand` stays with one body: it walks to things it sees, looks at them, opens the doors indoors, goes round what it hits and slows down beside furniture. `Life._live` and `live_in_world.py` use it. Five runs of 15 minutes each, with the reflex on in both: 3.9 to 2.0 knocks a minute, mean pain 0.51 to 0.29, time at 0.6 or more 10% to 0%, and 15.6 to 26 square metres of floor visited.

### 22. A short infancy teaches almost nothing: the learning rate is still warming up

- **Finding:** `warmup_steps` is 2,000 in `brain/config.py`. The default infancy is 2 days of 200 steps, so it ends at a fifth of the full learning rate. This test's infancy of 20 steps ended at 1%.
- **In use in this test:** `--set warmup_steps=200` for an infancy of 400 more steps. Its effect is not known yet.
- **Suggested fix:** choose the warm-up from the number of steps the infancy has, and warn when `--day-steps` is so low that little can be learned.
- **Fix tested:** the life plans its warm-up from its infancy's steps, a tenth of them (`brain/schedule.py`, `run_life.planned_warmup`): 40 steps for 2 days of 200, 2 for 20 steps. `Config`'s 2,000 is unchanged (the lesion study reads it); the life's own config carries the plan, so its later nights go on at the same rate. The owner's `--set warmup_steps=` is kept. A checkpoint loaded under a new warm-up takes the new rate from its first step. `--day-steps` under 50 is said to teach little. `live_in_world.py --accelerated STEPS` plans its warm-up the same way.

### 23. `./hbp update --dirty` conflicts with its own earlier dirty builds

- **Symptom:** the second time the same lines are changed, the update stops with "Your change conflicts with one of its own" and suggests undoing a self-change. The life had made none.
- **Cause:** every dirty build is a new commit on the same base commit, so two of them that change the same lines conflict when merged into the life's clone.
- **Worked around:** the same merge with `-X theirs`, after checking that the clone held only dirty builds.
- **Suggested fix:** base each dirty build on the last one, and name the real cause in the message.
- **Fixed:** each dirty build follows from the last (`refs/hbp/dirty`); a failed merge names the life's self-changes by id, or takes the new working tree over the owner's own earlier dirty builds, or gives git's words. `test_hbp`.

### 24. Inherited speech mixes scripts

- **Symptom:** the being spoke in Chinese, Korean and Cyrillic letters as well as Latin ones.
- **Cause:** the donor's vocabulary covers many languages, and nothing limits which tokens may be said.
- **Fix tested:** inherited speech may only use tokens in plain ASCII. What it hears, reads and learns from is not limited. None of six replies afterwards had a foreign letter. This does not make its words make sense (issue 17), and it should be a setting for homes that speak another language.

## A new life, and the house

### 25. The world draws at full speed with nobody in it

- **Symptom:** the realistic world on the CPU renderer used 498 to 543% processor time with no being and no visitor connected.
- **Cause:** `_rest_render_now` rests only when a connected being sleeps, and `hbp` passes `--rest-render` only in some placements.
- **Fix tested:** with `--rest-render` the world also rests while no being is connected, at 60 loops a second: 20%. `hbp` should pass it for a CPU-rendered world too.
- **Fixed:** `hbp` passes it for a world drawn on the CPU (CPU images, `--render cpu`, or the plan's world on the CPU, which then renders there). `test_hbp`.

### 26. A new life on kept settings loses its sight and hearing

- **Symptom:** after `life-home` was replaced, the life logged `Training paused: no connected host serves vision, hearing, speaker`, and the features host `SSLV3_ALERT_HANDSHAKE_FAILURE`, for ever.
- **Cause:** the enrolled devices are kept in the life's volume, and the features host keeps the old join code.
- **Workaround tested:** `./hbp pair`, then `./hbp setup … --features-join CODE` and `./hbp up`. A command for starting a new life would avoid this.
- **Fixed:** `./hbp pair hosts` then `./hbp up` (docs/setup.md, "A new life"); the host's error and the life's log say the code is not this life's and how to pair again; `./hbp check` is red with the command. `test_hbp_machines`, `test_distributed_fixes`.

### 27. A life talks all the time and answers with stock sentences

- **Symptom:** 235 lines spoken in 13 minutes, many of them the same; many replies were "I'm not sure I understand '…'".
- **Cause:** a young motor cortex chooses to speak at almost any moment, and `Mind._question_for_you` uses a fixed sentence without a borrowed voice.
- **Change:** `talk.Pace` spaces out its own remarks and does not repeat them; with inherited speech the question is answered in its own words. Unit tests pass; it has not been heard in a live life yet.

### 28. The designed house is bare, and its bedroom and kitchen have no windows

- **Change:** `scripts/decor.gd` and `data/decor.json` add rugs, curtains, pictures, wall cupboards, tiles, a cooker hood, shelves and plants, and the bookshelf is full. They are only drawn: no collision, no id, nothing in the observations.
- **Open:** windows for the two rooms change the walls and the daylight in both worlds. The people are still plain jointed figures.

### 29. The life's page answers "502 Bad Gateway" for hours while it grows up

- **Cause:** with `--grow-when now` the life opens its page only after the last accelerated day, and the door has nothing else to show.
- **Fix tested:** `deploy/container/progress.py` reads the life's log and shows the day, the step, the learning error and the expected finish. The door shows it in place of its own error page (`error_page 502`); the status stays 502, so checks see what they saw before.
- **Fixed:** the service `progress` in `deploy/compose.yaml` (the life's account, its home read-only, its own address on the life's network); the door's 502 page comes from it. `test_progress_page`, `test_hbp`.

### 30. The night after an accelerated day teaches almost nothing

- **Seen:** one night, after day 1 of 22, with `--accelerated-night-minutes 5`. Consolidate, practice and tune each reported "nothing new in the journal since the last sleep"; connect reported that it cannot read yet; improve was cut short by its time and undone.
- **Likely cause, not checked in the code:** an accelerated day writes nothing to the journal that the night learns from.
- **Also seen:** the learning error at step 20 was 11.80 on day 1 and 11.84 on day 2. One day is too little to judge by.
- **Open:** later nights, and whether 22 such days are enough for a life that can manage in the house.
- **Cause found:** the guess was right. The night's consolidate, practice and tune read the journal that a Mind writes when it is told something, and an accelerated day has no Mind. A second cause: practice and improve train through sleep on a file of their own, which sleep reads only to its last blank line, and under an inherited language's vocabulary that file had none.
- **Fix tested:** what the people of the house said to it each accelerated day goes to the journal at the day's end, before its night (`growing.DayWords`; a `grow` phase in a real night does the same), and practice's and improve's material ends with a blank line. With a talking house, a night after one accelerated day consolidates exactly that day's lines and tunes on them (`tests/test_growing_up.py`, `tests/test_practice.py`). Connect still says it cannot read yet: its round waits for the curriculum's reading gate, which opens at one year of age, by design.
- **Also checked:** the learning error of 11.80 and 11.84 is the warm-up (issue 22): at step 20 of a 2,000-step warm-up the rate was 1%. Nothing else was found keeping it from learning: every trainable parameter is in its optimizer, four accelerated steps of the test brain move 21 of its 23 regions (the basal forebrain and the social region learn from what so short a day did not bring), and the day's lines now reach the night.

## Tests

- With the changes, these pass: `test_growth_budget`, `test_advisor_yields`, `test_night_teacher`, `test_region_placement`, `test_language_donor`, `test_mindview`, `test_interfaces_mind`, `test_mind_round2`, `test_thinking`, `test_growing_up`, `test_embodiment`, `test_live_senses`, `test_visit_address`, `test_hbp_visit`, `test_research_visit`, and the day learning and friendship tests. The full test suite was not run. The patch adds `test_reflex`, `test_english_speech` and `test_talk`; the other fixes have no tests of their own.
- `tests/test_advisor.py::test_fetch_makes_its_model_with_llama_cpps_own_tools` fails in the `hbp:cpu` image, with and without the changes: it needs Docker.
