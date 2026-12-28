# Training trips: the life on a rented machine for a while

The Spark is the life's home, and its brain is as large as the Spark can train in a night. For
a big stretch of training you can send the **whole life**, its brain, every memory and the
research record, to a machine you rent with more GPUs, let it train there for days, and bring it
home again. That is a **training trip**: `./hbp trip`.

Your decision, as owner: **everything goes, with no encryption at rest.** It travels over SSH
(encrypted on its way), and it lies unencrypted on the rented machine while it is there; when it
comes home, the copy there is deleted. The people who take part were told so in the consent text
([research/consent.md](research/consent.md#training-trips-away-from-the-house-for-a-while)), and
agreed to it; the people it met who never consented keep their voice and face at home (below).

```bash
./hbp trip out --host me@gpu.rented.example --hours 72   # on the Spark, by day
./hbp trip status                                        # where it is, since when, who stayed home
./hbp trip status --remote                               # and the training stretch's last lines there
./hbp trip home                                          # back: checked, living here again, the copy there deleted
```

## How it travels

```
 home network: the Spark never reaches the internet, and the trip changes nothing of that
 ┌──────────────── DGX Spark ─────────────────┐
 │ ./hbp trip out                              │   stays home: its keys and tokens, the
 │ 1 the life stops; the trip.out row          │   fetched books, and the voice and face
 │   (research paused, saying why)             │   of people who never consented
 │ 2 packed in a container with no network:    │   (~/.config/hbp/trip/held)
 │   life-home.tar, record.tar, trip.json      │
 │   (every file's hash, the record's head),   │
 │   code.bundle, settings                     │
 │ 3 rsync -e "ssh -J gatewaypc" ...           │
 └──────────────────────┬──────────────────────┘
                        │ ssh to the gateway PC, over the home network
 ┌──────────────────────┴──────────────────────┐
 │ gateway PC: ProxyJump passes the connection │  end to end encrypted; it stores nothing
 │ on; the one machine with a way out          │
 └──────────────────────┬──────────────────────┘
                        │ ssh over the internet
 ┌──────────────────────┴──────────────────────┐
 │ rented machine, ~/hbp-trip                  │
 │ ./hbp trip arrive: the same image built,    │   unencrypted at rest there, as you
 │ the models and books fetched, the volumes   │   decided; deleted when it comes home
 │ landed, the writer up (the chain goes on),  │
 │ the training stretch started                │
 │ ./hbp trip leave: packed for the way home   │
 └─────────────────────────────────────────────┘
   ./hbp trip home: fetched back the same way, checked, landed, what was held back put back,
   the life started at home, the trip.home row; then ./hbp trip clear there and the folder deleted
```

The Spark has no way out, and the trip gives it none: its SSH connection goes to the gateway PC
(`./hbp setup spark --gateway`, the 32 GB GPU PC) over the home network, and ssh's **ProxyJump**
(`-J`) carries it on from there to the rented machine, end to end encrypted, nothing stored on the
gateway PC. Another machine with the internet can carry it instead (`--via USER@HOST`); only a
machine that is its own gateway (`./hbp setup all`, `spark gateway`) connects directly.

If you cut the gateway PC off with `./hbp offline --apply`, its own sshd has no way out either
(its gateway's namespace keeps one; the PC itself does not): `./hbp offline --undo` there for the
trip, and `--apply` again once it is home. `./hbp trip out` tries the way first and says so,
before it stops anything.

## What goes, and what stays home

| | Goes | Stays home |
|---|---|---|
| **The life's home** (its volume) | its own clone of the code; its checkpoint and every sidecar beside it (the night's ledger, the tuner, its schedule, its practice logs, its autobiography); every memory folder (people, life memory, episodes, diary, activities, addressee, computer); its journal (`corpora/text/learned`) and your own books (`corpora/text/own`); its workspace; its forks | its world's being token, the enrolled devices' keys, the research and page tokens (the rented machine is given its own); the books `./hbp fetch` fetches again there (`corpora/`); what it saw (the day's frames, `day-frames/` and any not yet archived) and the brain's history (`checkpoints/history/`): nothing on a trip reads them, and they would travel by the hundred GB ([data.md](data.md)) |
| **The record** (its volume) | every day file of the chain, the sessions, the participants registry, the anchors' local copy, the verified prefix, alerts, replays | the research token, the visitors' join tokens |
| **Settings** | the Spark's, with its night window and welfare rules (`welfare.toml`); no world, gateway, anchors, core shards, robot or battery there | the join codes and keys to your other machines, your API key |
| **People** | everyone's words; the voice prints and face views of the owner, of the household (the house's AI roles) and of every researcher and guest who consented | the voice prints, voice views and face views (and the scores kept for their prints) of everyone else: people it met who are not registered (and anyone registered without a consent record), unless `--include-all-biometrics` |

`brain/trip.py` holds these rules (`stays_home`), and nothing that stays home is overwritten when
the life comes back.

## People's voices and faces

The consent text researchers and guests agree to includes training trips: the life, their data
with it, may be trained for a while on a rented machine outside the house. So anyone who consented
goes whole.

Only three kinds of people's voice and face go: yours, the household's (AI roles, not people)
and those of researchers and guests who consented. On `./hbp trip out` everyone else is listed,
and by default **their biometric data stays at home**:

- anyone in the participants registry without a consent record (the registry's `add` never makes
  one, so only an entry made by hand), by pseudonym, each with how many voice views, face views and
  voice prints the life keeps of them;
- people it met who are not registered at all (a stranger, a guest never registered, someone it
  met before it learned their name, someone who withdrew), as one count of people-memory records
  and of their views: they never consented to anything. Never by name.

Their biometric data is taken out of every people memory that goes (its own and its forks'), kept
in `~/.config/hbp/trip/held`, and put back when the life returns, byte for byte when the people
memory did not change there. **Their words go all the same** (in its life memory, its journal and
the record: they run through all of it), as you decided, and the output says so.
`--include-all-biometrics` sends everyone's
voice prints and face views: the output says it in capitals, and the `trip.out` row in the record
says it (`include_all_biometrics`). The row carries the same counts (`held_back` by pseudonym,
`held_back_unregistered` as numbers), never a name.

A withdrawal asked for while the life is away is carried out once it is home again
(`./hbp participants withdraw`, as always): the forgetting runs on the life that came back.

## On the rented machine

It needs Docker with Compose v2 and the NVIDIA Container Toolkit, `git`, `python3` and `rsync`,
your SSH key, an **ordinary account** in the `docker` group (not root: `./hbp` gives the owner's
files to it), and room for the images (~20 GB while building), the models, the books (~15 GB) and
the life (its checkpoint's generations, its memories and its record) twice over.

`./hbp trip out` sends the pack, your code (a git bundle of your commit) and the settings to
`~/hbp-trip` there (`--path` for another folder), and starts `./hbp trip arrive` there as a
process of its own, which:

1. builds the same image from the same commit (`./hbp` builds where it runs, as on a GPU PC);
2. fetches the models of the Spark's preset and the books its nights read (`./hbp fetch`: that
   machine has the internet);
3. lands the life and its record in volumes of their own, and provisions them (tokens of their own);
4. starts the record's **writer**: the same code, continuing the chain from the row the Spark left
   with (`record.open`, then `trip.arrived`, which names the GPUs);
5. starts the **training stretch** in the life's container, as the life.

**A dropped connection does not stop a trip.** The rented machine's long steps (`arrive`: the
build, the fetch, the landing, the writer and the stretch's start; `leave` on the way home) run
there detached, in a session of their own, each with its pid, its log and, when it ends, its exit
status in `~/hbp-trip/steps/` (`arrive.pid`, `arrive.log`, `arrive.json`). `./hbp trip out` and
`./hbp trip home` ask after them every 30 seconds (`./hbp trip poll` there) and print their
progress; if the connection drops, they say so and keep waiting (up to a day), and a step that
never reached the machine is started again. The stretch itself is a container of its own there.
Copies (rsync, with `--partial`) and short commands cut off by a dropped connection are tried
again, waiting longer each time. A real failure is handled as before: on the way out whatever
reached the machine is cleared and the life lives at home again; on the way home nothing here
changes and the copy there is kept. If you stop `./hbp trip out` while it waits (Ctrl-C), the
life counts as away: `./hbp trip status --remote` says how it is going there, and `./hbp trip
home` brings back whatever is there (checked, as always, before it replaces anything).

## Its cards, its teacher and its senses there

**Rent one machine with several GPUs, not several machines with one.** A trip goes to one machine
(`--host`): its cards share that machine's own fast link, while two rented machines have nothing
faster than the internet between them, and nothing here trains one brain across them. `./hbp fit
--with cloud:h100-80gb*2` counts one machine with two H100s (`*3`, ... the same); `./hbp fit` with
two separate `cloud:` machines takes the largest and says the other waits.

What each card does there ([brain/trip.py](../brain/trip.py) `trip_cards`, said in the stretch's
log as it starts):

| cards in the machine | card 0 | the cards between | the last card | what the extra cards give |
|---|---|---|---|---|
| one | the brain, its teacher (at most 30% of the card) and the senses' encoders | | | |
| two or more | a stage of the brain (the rest of the brain and the first workspace layers) | a stage of the brain each | a stage of the brain, beside its teacher (at most 30% of the card, the largest of its family that fits, in 4-bit) and the senses' encoders | **room for the brain itself**: its workspace's layers spread over every card ([brain/growth/cards.py](../brain/growth/cards.py)), so a larger brain trains whole and grows further |

**The brain trains on every card** ([brain/regionparallel/cards.py](../brain/regionparallel/cards.py)):
each card after the first serves a stage of the workspace, in a process of the life's own, over the
machine's NVLink or PCIe; the cut gives each card layers by its speed within what its memory holds,
and is cut again after every growth step. Only the workspace's layers are cut: the rest of the
brain (its language, its regions) trains on card 0, so that card bounds the rest and the others the
workspace. The teacher and the senses share the last card: every card gives the brain room, and
they take a card of their own only where the brain's stage there would hold less than one layer.

What `./hbp fit` counts there (a new brain; 8-bit optimizer; estimates): on **one H100** the
largest that trains whole is `spark-donor` (5.07B; `spark-max` lives there, its nights training
part of it), and it grows to 5.56B; on **one machine with three**, `spark-max` (8.17B) trains
whole across them and grows to ~22.6B on these machines; with **five**, ~37.8B. A moment takes
~0.05 s on each: **more cards make the brain bigger, not a moment faster** (a moment passes the
stages in turn). At night only the workspace's share of the work is pipelined over the cards
(rows in flight keep each busy), so the night's windows stay about what one card would train if it
could hold the brain: ~59,000 for `spark-max` on three H100s, against ~56,000 for one card of its
kind (fit's lines say each case's figure).

How: every process the trip starts reads it from its environment, never from the life's config
(so nothing of it comes home): `HBP_TEACHER_HERE` and `HBP_TEACHER_HERE_GB` (which teacher, at most
how much), `HBP_OPEN_CORE_DEVICE` (its card, the last: [brain/core/backend.py](../brain/core/backend.py)),
and `HBP_STANDBY_SENSES` (the senses' card). The night's memory budget counts only what its teacher
holds on the brain's own card ([brain/growth/budget.py](../brain/growth/budget.py)).

**Its senses go with it.** Its feature hosts (a laptop, a 1080) stay home and cannot be reached
from there, so on a trip the life encodes its senses itself, its **standby**
([brain/regionparallel/launch.py](../brain/regionparallel/launch.py)): DINOv2 and Whisper's encoder,
at the same 448 px and the same fingerprints as at home (one function: what it perceives does not
change with where it is), on the card the table gives them, else its CPU. Without that its infancy
and its relived days would wait for a host that never comes.

## The training stretch

What the life does there is what its nights do (`night.py`: the day's diary, consolidate,
practice, connect, tune and grow, improve), on its journal, diary and life memory, **at the rented
machine's size**: every round measures its own memory budget on that machine, as a night does on
the Spark, and tune may grow the core into it (the owner's `./hbp grow` plan's steps first).

- **By day, rounds back to back.** Each round is a night's length at most (4 hours), ends 5
  minutes before the house's night opens, and runs `night.py --stretch` with its own window: a
  round is not a night of the house, so it neither reads nor writes the night's ledger. Each is
  said to the record as a `night` report row with `accelerated: true` and `trip`.
- **Inside the house's night, its real night.** 01:00–05:00 on the house's clock (Europe/Oslo,
  [world/locale.json](../world/locale.json)), whatever the rented machine's own zone, its night
  runs under the usual rule, one night a night ([night.md](night.md)), and the writer judges its
  report by its own clock as at home. The welfare rules run in the writer there as here.
- **It changes no code.** The gate's sandbox stays home (its AppArmor profile is the Spark's), so
  a trip runs with `--self-change off --self-approve-tools off`.
- **Until** `--hours N` or `--until TIME` (on the house's clock: `08:00`, `2027-01-10 08:00`), or,
  without either, until you bring it home. When the stretch ends it waits.

A round cut short by `./hbp trip home` is not kept: the checkpoint is the last round's, as a night
left behind is not saved. `./hbp trip home` does not come inside the house's night, when its real
night runs there (`--now` does, and that night is cut short and not kept).

## The record

| Row | Written | Says |
|---|---|---|
| `trip.out` | at home, by the writer, on your word | `why` (`a training trip to HOST`), the host and folder, until when, what goes, `held_back` (by pseudonym, with counts), `held_back_unregistered` (counts), `include_all_biometrics`, `words_go`, the research sessions it ended. It **pauses research** like a welfare row, and **no night lifts it**: only `trip.home` (or `./hbp resume`) |
| `trip.arrived` | there, by its writer | the machine and its GPUs: the chain goes on there |
| `night` (`report`, `accelerated`, `trip`) | there, by the life | each round of the stretch and each real night |
| `trip.home` | at home, by the writer, on your word, once the checked copy is in place and the life has started | `why` (`returned from HOST`), what the checks found, whether the copy there is `to be deleted` or `kept`, how long it was away, where the copy from before is kept; it lifts the pause |
| `trip.cleared` | at home, by the writer, on your word | what became of the copy there: `deleted`, or `not deleted` and why |

The life cannot write these rows itself (they are the writer's own), and only your account may
ask the writer for them.

## Coming home

`./hbp trip home`:

1. there: the stretch stopped, the writer stopped, the life and its record packed;
2. fetched the same way (through the gateway PC) into `~/.config/hbp/trip/back`;
3. here, with everything stopped, **beside home and not over it**: landed in two volumes of its
   own (`hbp_trip-stage-life`, `hbp_trip-stage-record`), and what was held back put back into it;
4. **checked there**: the record's chain is intact and still passes through the row it left with
   (its seq, its hash), every file that left came back (a temporary file or lock aside), the
   checkpoint loads, and its memories load (every people memory, every life memory, every JSON
   file beside the checkpoint). If anything fails, home is exactly as it was before the return
   began (the life as it left, stopped), the copy there is kept (stopped there), and it says
   what failed; `./hbp trip home` again fetches anew, `--force` takes it as it came back;
5. only then: the copy that was here packed into `~/.config/hbp/trip/before`, and the checked copy
   swapped in (what stays home kept);
6. the life started here, and `trip.home` written: research may begin again. If it does not start,
   or the record does not take the row, the copy from `before` goes back in place: home is as it
   was before the return began, and the copy there is kept;
7. the copy there deleted (its containers, volumes, image and `~/hbp-trip`), and `trip.cleared`
   says so; `--keep-remote` keeps it, and the output reminds you that everyone's data is in it;
8. it says where the copy from before its return is: `~/.config/hbp/trip/before` (owner-only,
   everyone's data in it). Remove it once you are content: `rm -rf ~/.config/hbp/trip/before`.

**If it grew there beyond what the Spark trains in a night**, it comes home all the same: you
chose to keep it whole and train less. It lives on the Spark at its new size, and its nights
train what fits.

## A newborn's infancy on a rented GPU

Its infancy (`run_life.py`'s accelerated days: four copies of the reference house at once, a
caregiver's hand fading from birth, each day lived and learned from as fast as the machine goes)
is where it learns the most from the least wall time, and where a slow machine hurts most: on a
CPU, or a CPU and an old card ([first-deployment.md](first-deployment.md)), an accelerated day
takes days. So a **newborn** (no brain yet: `./hbp setup` and `./hbp fetch` done, never `./hbp up`)
can live its infancy on a rented GPU and come home to start its life:

```bash
./hbp trip out --host me@gpu.rented.example --infancy --days 6   # a newborn: its infancy there
./hbp trip status --remote                                        # "[grow] day 3 done ..."
./hbp trip home                                                    # back, grown up: ./hbp up starts its life here
```

The trip is the same as any other (packed, sent through the gateway PC, the same image built
there, the record's chain going on there, checked on the way home, the copy there deleted); only
the work there differs: in place of the training stretch, `python -m brain.trip infancy` runs
`run_life.py --only-grow --grow-when now --accelerated-days DAYS` once, with the life's own options
(its preset and senses), at the rented card's size and speed (bf16, the 8-bit optimizer), and then
waits to be brought home. `./hbp trip out --infancy` refuses a life that has a brain already: its
infancy is behind it. Nothing personal exists yet for a newborn, so nothing is held back (the
owner's enrolment, if done, goes with it as always). At home its schedule says its accelerated
days are lived, so `./hbp up` starts it living in real time; its first nights at home train in RAM
in fp32 with plain AdamW (a checkpoint written with another optimizer opens: `load_payload`).

## While it is away

- `./hbp up` and `./hbp update` refuse on the Spark: what is here is the life as it left, and its
  record goes on there; starting it here would fork both. `./hbp status` says where it is.
- Research is paused (the record says why), and the life's pages here are stopped with it.
- The anchors' machine gets no daily anchor (the record's jobs are stopped here); the next one
  after its return anchors the chain as it continued.
- A backup made now backs up the life as it left.

## What was run here

`tests/test_trip.py`: a round trip on folders where nothing trained comes back byte for byte,
its record's chain continuous through the row it left with; the voice and face data of a
registered person without a consent record, and of people it met who never registered, stays home
and is put back, and goes with `--include-all-biometrics`; what
trained there comes home with what was held back merged in; a lost file and a rewritten row are
refused; a trip does not leave inside the house's night; every connection to the rented machine
jumps through the gateway PC, and nothing touches a route or the offline rules; `trip.out` and
`trip.home` are written and the pause holds through its nights there; the copy there is removed,
or kept with `--keep-remote`; the stretch's rounds keep out of the house's night and its real
night runs once. ssh and rsync were stand-ins acting on a folder, Docker a stand-in running
`brain/trip.py`'s steps on folders, the record's writer its own code on a socket. **Not run
here:** real SSH and rsync, Docker, a rented GPU, a real night's training on a life's checkpoint,
and the time and disk a real life's pack takes.
