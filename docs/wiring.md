# How it is wired: every capability, from `./hbp up` to the code that does it

Every part of this project has unit tests, and they pass. That alone does not say the
part is ever switched on when the life runs on your machines: a test can call a function
that the deployed life never calls. That happened (`live.py --autonomous` set something
nothing read). This page follows each capability the README and the docs promise along the
path a deployment really takes, and says, for each, whether that path reaches it.

**The path.** On each machine, `./hbp setup ROLE` writes your settings (`hbp.json`), and
from them the files Compose reads: `compose.env`, the life's `life.env`, the door's
`door.conf`, the gateway's `web-gateway.toml` (`hbp`, `render`). `./hbp up` provisions the
volumes (`deploy/container/provision.py`), chooses the compose files and the profiles for
the machine's roles (`compose_files`, `role_profiles`), and starts the containers. Compose
gives each its command, environment, mounts and networks (`deploy/compose*.yaml`);
`deploy/container/entry.sh` turns the command into a process (the life's is `run_life.py`,
which runs `live_in_world.py`'s life); the process parses its options and reaches the code.

**How it is checked.** `tests/test_wiring.py` walks that path for every machine `./hbp`
sets up (the Spark with its gateway beside it, on another PC or not yet; without the gate's
sandbox; with its night moved; CPU and CDI; the world PC with and without its speech
recogniser, its desktop or the reference world; the 32 GB GPU PC with the gateway, and with
the writer of its code changes beside it; the 12 GB GPU PC; the anchors' machine; one machine
for everything, with and without a code writer). It renders the compose files the
way Compose does (and checks that against `docker compose config` where Compose is
installed), parses the life's real command line with `run_life.py`'s own parser, and checks
that every socket, port, name and mount one side uses is where the other side serves it.

## The statuses

| Status | Means |
|---|---|
| **Wired and tested on the deployed path** | a test follows the deployment to it: the command line, environment, mounts and names the containers really get, and the code they run |
| **Wired, but only unit-tested** | the deployed process reaches it, but the tests exercise the code alone (or only outside the containers) |
| **Built but not reached when deployed** | the code exists, but nothing `./hbp up` starts ever calls it |
| **Documented but missing** | the docs say it works, and there is no code doing it |
| **Reached, but configured wrong** | the deployment reaches it with a wrong default, a missing flag, or a name, port or socket one side has and the other does not |

## In short

Of the 49 capabilities below, before this pass: 32 were wired, **11 were reached but
configured wrong**, **5 were built but not reached when deployed** (one of them, the robot,
by design), and **1 was documented but missing**.

After that pass: 28 wired and tested on the deployed path, 18 wired and unit-tested, 2 built
but not reached (knowing a face from its camera; the robot, by design), and 1 documented
but missing (the ablation that would show its self-state changes what it does). Since then,
changing its own code at night, which needed a voice it did not have, is written by the
Claude model the owner chose, through the code writer on the gateway PC (below): 29 wired
and tested, 17 wired and unit-tested.

Now, with the three left built: **31 are wired and tested on the deployed path** (knowing a
face from its camera, and the robot as the robot role, join them), **18 wired and
unit-tested** (the self-state ablation joins them: in `selfcheck.py` and the daily battery,
its deployed path the battery's, which no test follows into the containers), and none is
built but not reached, documented but missing, or configured wrong. What is left is under
[Open](#open).

What was wrong, how it is fixed, and the test that follows the deployment to it:

| What was wrong | Fix | Its test |
|---|---|---|
| **The life lost its teacher.** Compose ran a separate device coordinator in the life's network namespace on port 47475. The life's own process starts the coordinator its remote teacher needs on the same port (`brain/remote.py`, as `docs/distributed.md` says), and two cannot listen on one port. The container started first and won: the life printed "Teacher ... is not available (OSError: Address already in use). Training continues on the corpus alone", by day, in its infancy and every night. Its aux brains and its body's devices failed the same way. | No `coordinator` service: the life is its own coordinator (`deploy/compose.yaml`, `entry.sh`, `hbp`). The systemd units say `Conflicts=` the life and the night. | `test_wiring`: nothing else is in the life's network namespace or runs a coordinator, on every machine; `test_hbp` boundaries |
| **No sight by default.** The life was started with `text,hearing,scene`: no vision. The mirror test, a film's picture, the house it sees, and the GPU PC's DINOv2 were never reached. The Spark presets' memory plans already count all three senses. | `text,hearing,vision,scene` by default (`hbp` `LIFE_MODALITIES`; docs and `life.env.example`) | `test_wiring`: the life's parsed command line sees, hears and has a body |
| **Its senses went dark after its infancy.** `run_life.py` opened the feature port for its infancy's trainer and then asked again for real time; the second found port 47476 taken, so in real time it saw and heard nothing and knew no voice by its print, until a restart. | `live_in_world.feature_source` opens it once per run and reuses it | `test_wiring::test_the_feature_port_is_opened_once_for_a_whole_life` |
| **Its nights could not consolidate.** `./hbp fetch` fetched no text unless asked (`--corpora`). Consolidation replays what it knew and measures forgetting on ordinary text, and stops without any ("no ordinary text under corpora", `brain/agency/sleep.py`); so would practice, tuning and the battery's reading. | `./hbp fetch` on the Spark fetches the books (Gutenberg, about 15 GB) by default; `--corpora` adds speech, `--no-corpora` fetches neither | `test_hbp::test_fetch_downloads_models_but_nothing_for_the_house` |
| **Aux brains and hosted models were never its consultants.** The life's Mind had a bare body; only `talk.py` and `live.py` took the enrolled devices into it, so an aux brain on a phone, or the teacher's model on the GPU PC, was never a model the life could consult. | The life's body is the device coordinator's, as `talk.py`'s (`live_in_world.Living`, `embody`) | `test_wiring::test_the_life_s_body_is_its_enrolled_devices_and_their_models_are_its_consultants` (the life's own `Living`) |
| **`./hbp check` could not see its devices.** Its device checks ran in your container, which cannot see the life's `~/.brain`: the teacher host, the feature hosts and the aux brains were always skipped. | They run as the life, in its container (`hbp` `life_device_check`; `system_check.py --only`) | `test_wiring::test_the_life_s_device_checks_run_where_its_devices_are` |
| **The record's writer kept 01:00–05:00 when you moved the night.** A night moved with `--life-args "--window ..."` reached the life, not the writer, which judges night reports and lifts a welfare pause on the next night by its own window. | `HBP_NIGHT_WINDOW` follows the life's `--window` (`hbp` `compose_env`) | `test_wiring[spark-its-night-moved]` |
| **Enrolling before the first `./hbp up` could not make a voice print.** The docs ask you to enrol before its first moment; the GPU PC's speaker model reaches the enrolment only through the door, which nothing had started yet. | `./hbp enrol` starts the door first | `test_hbp::test_enrol_says_what_comes_next_whether_the_life_ran_or_not` |
| **The life's page ignored `--learn-every`.** `run_life.py` built its page without it, so turns on the page trained the policy on the default while turns in the world used yours. | passed through | `test_wiring::test_the_life_s_page_trains_its_policy_as_often_as_its_world_turns_do` |
| **The world's token refusals were checked four ways.** The same check was written inline in the two clients, the visitor and the server. | one function, `world.join_tokens.refused_for_token` (and `token_refusal` to make one) | `test_wiring::test_every_client_and_the_server_ask_one_function_whether_a_token_was_refused` |
| **Its weaknesses survey never read its body or its memory** (built, not reached). `register_probe` had no caller. | the night's improve phase registers the mirror mark test and who-said-what (`brain/eval/probes.py`), each only for a brain that has a body or a life memory, each looking at the survey's deadline before every item | `test_improve` (two tests) |
| **`live.py --autonomous` did nothing** (built, not reached; documented as working). It set `session.autonomy`, which nothing read. | its loop runs while nobody speaks, on the page server's own loop (`brain/autonomy/loop.py` `unprompted`, `drive`); an awake-time consolidator nothing ever ran is gone, and the docs say its learning is the night's | `tests/test_autonomy.py` |
| **`neutral_tokens` said the selfhood evaluation used it** (documented, missing). Nothing did. | the self-state ablation runs it on the brain: `brain/eval/selfstate.py`, in `selfcheck.py` and the daily battery, with a preregistered threshold | `tests/test_selfstate.py`, `test_research_protocols` |
| **Its nights could never change its code** (wired, but never reached: the `code` means needs a writer, and by default it had no voice). | The owner's decision: the Claude model they chose writes the change, at night only, through the code writer on the gateway PC (`world/code_writer.py`) and the Spark's code relay (`world/code_relay.py`); `./hbp` gives the life `--code-writer` and starts the relay, and the gateway PC's code writer with `--code-writer-key-file` and `--code-writer-model` ([self-change.md](self-change.md#who-writes-its-code-changes)) | `test_wiring` (the life's `--code-writer`, the relay's socket, record and window, the door's port, the code writer's settings, port and firewall, the key only in its volume); `tests/test_code_writer.py` (a tiny brain's night keeps a change through the gate) |

## The capabilities, one by one

Paths are `file:line`. `hbp` is the `./hbp` script; `compose` is `deploy/compose.yaml`;
`entry` is `deploy/container/entry.sh`; `liw` is `live_in_world.py`.

### Its senses

| Capability | Deployed path | Status |
|---|---|---|
| Borrowed vision (DINOv2 on the GPU PC) | `hbp:450` `LIFE_MODALITIES` → `hbp:466` `life_env` → `entry:43` `run_life.py ... $LIFE_ARGS` → `liw:192` `feature_source` → `brain/regionparallel/launch.py:154` `start_features` (port 47476) ← door `hbp:485` (47476 → the life) ← `compose:426` features → `entry:118` `brain.regionparallel host` → `brain/regionparallel/host.py:91` (the join code's host, 47476) | **Wired and tested on the deployed path** (was configured wrong: no vision by default, and the port opened twice) |
| Borrowed hearing (Whisper's encoder) | the same path | **Wired and tested on the deployed path** (was configured wrong: the second port) |
| Speech recognition of visitors, on the world PC | `./hbp setup world gpu --card 16gb` → `hbp:432` `world_args` (`--asr http://asr:8300/v1`) → `compose:365` world `WORLD_ARGS` → `deploy/container/world.sh` → Godot; `compose:457` asr (alias `asr`) → `entry:129` `world.asr_host --port 8300` | **Wired and tested on the deployed path** |
| Your voice print, enrolled | `hbp:2295` `./hbp enrol` (the door started first) → `compose run life as-life scripts/enrol_owner.py` → `scripts/enrol_owner.py:126` `speaker_source` → the feature host's speaker model through the door (47476) | **Wired and tested on the deployed path** (was configured wrong: no door before the first `up`). It needs the GPU PC up: enrolled before it, you are known by your voice's signature until you enrol again (`docs/setup.md`, step 7) |
| Knowing you by your voice, at the life | `liw:457` its feature source → `brain/interface/session.py:72` `life.voices.attach(model)` → the people memory | **Wired and tested on the deployed path** (was configured wrong: no feature source after the infancy) |
| Knowing you in the world by name and look | the world names a visitor; `scripts/enrol_owner.py --avatar --look` → `brain/memory/people.py` | **Wired, but only unit-tested** |
| Knowing a face from its camera | the world's observation: `Seen.face` (`world/world.py` `face_box`, `world.gd` `face_box`, a robot's detector through `world/robot/perception.py` `face_in_view`) → `liw` `tick` → `brain/memory/recollection.py` `observe` → `brain/memory/faces.py` `FaceListener` (attached to the brain in `brain/interface/session.py`) → the life's feature source (`liw` `feature_source`, port 47476) → the GPU PC's DINOv2 → `brain/memory/people.py` `face:<fingerprint>`; enrolment: `./hbp enrol --face` → `scripts/enrol_owner.py --face` | **Wired and tested on the deployed path** (was built but not reached: nothing supplied the cue). `test_wiring::test_the_life_knows_a_face_from_its_own_eyes_through_its_hosts_vision_encoder` (the life's own `Living` on the reference world); `tests/test_faces.py` (both worlds, the robot's perception, enrolment) |
| Its teacher (its infancy, its days' learning, every night) | `brain/teachers.py:65` (`spark-donor`: `remote:auto:Qwen/Qwen3.5-9B`; `:76` `spark-max`: 27B) → `brain/teacher.py:239` `_load_remote` → `brain/remote.py:80` `shared_coordinator` (port 47475, in the life's process) ← door (47475 → the life) ← `compose:442` teacher → `entry:124` `brain.distributed worker --join ... --models` (the card's model, `brain/machines.py`) | **Wired and tested on the deployed path** (was configured wrong: the coordinator container held 47475). The Spark's preset must match the GPU PC's card (`spark-max` with the 32 GB card); `./hbp check` now says, as the life, when no device hosts its teacher |
| Aux brains on phones, and hosted models, as consultants | `liw:473` `embody()` → `brain/remote.py:682` → `brain/selfhood/body.py` offers → `brain/agency/build.py:85` `build_mind(body=...)` → `brain/agency/mind.py:706` `Mind.embody` takes them up | **Wired and tested on the deployed path** (was built but not reached) |
| The donor's language (Qwen3.5-2B-Base, 4B with `spark-max`) | preset `language_init` → `./hbp fetch` (`hbp:2640`, `scripts/fetch_models.py --role spark --preset`) into the models volume (read-only at `/srv/hbp/models`, `HF_HOME`) | **Wired, but only unit-tested** |

### What it does

| Capability | Deployed path | Status |
|---|---|---|
| The Mind deciding each turn (look again, ask, consult, use a tool, recall, think, answer) | `liw:481` `build_mind` (no `--no-mind` on its command line) → `brain/agency/mind.py:879` `turn`; the page's turns through `run_life.py:219` `live` | **Wired and tested on the deployed path** (its command line here; the turns end to end in `tests/test_life_in_godot.py`). Was configured wrong in one detail: its page ignored `--learn-every` |
| `use_tool` and the helpers it writes | `liw` `helper_settings` (your paths hidden, self-approval as you allow) → `brain/agency/tools.py:161` `ToolBox`, `:448` `self_approve` (contained) | **Wired, but only unit-tested** |
| Its computer (search and read, read-only) | `compose:57` `HBP_WEB_SOCKET` → `liw:509` `open_computer` → `world/web_gateway.py:1569` `web_socket` → the `web-sock` volume → `compose:244` gateway (beside the life) or `compose:302` web relay (`entry:91`) → the door's relay → the gateway PC's port 47480 (`world/web_remote.py:75`) | **Wired and tested on the deployed path** |
| Self-change through the gate, in the life's own sandbox | `deploy/compose.selfchange.yaml` (seccomp, AppArmor `hbp-life`, `systempaths=unconfined`) → `liw:333` `say_self_change` → `brain/guard/containment.py:471` `choose` | **Wired and tested on the deployed path** (`tests/test_life_profiles.py`, `test_wiring`) |
| The life's GPU through CDI | `hbp:943` `ensure_cdi` → `deploy/compose.life-cdi.yaml` | **Wired and tested on the deployed path** |
| The gate container, where the life's sandbox does not hold | `compose:142` gate → `entry:63` `brain.guard.sidecar serve --socket ... --stage ...` ↔ the life's `HBP_GATE_SOCKET`, `HBP_GATE_STAGE` (`compose.selfchange.yaml`) | **Wired and tested on the deployed path** |
| Changing its own code at night | `hbp` `life_env` (`--code-writer /run/hbp-code/code.sock`, where the code relay runs) → `liw` `improve_night` → `code_writer_of` → `brain/agency/improve.py` `feasibility` (the relay's status) → `means_code` → `world/code_relay.py` `night_change` → the `code-sock` volume → `compose` code-relay → `entry` `world.code_relay serve` (by night, its own clock; the budget; names stripped; `code_writer` rows through the writer's `--relay-user`) → the door's port 47481 → the gateway PC's `compose` code-writer (`web-net`'s namespace; `compose.code-writer.yaml` publishes 47481 to the Spark alone) → `entry` `world.code_writer serve` → the Anthropic API → whole files → the gate | **Wired and tested on the deployed path** (`test_wiring`; the night itself against a fake Messages API in `tests/test_code_writer.py`; the real API only with a real key: `./hbp check --code-writer`). Was wired but never reached: no voice by default |
| Friendship, and choosing to help, wait or decline | `liw` `_befriend` → `brain/selfhood/bonds.py` `Friendship` → `Mind._weigh_request` (`brain/agency/requests.py`: the choice and its measured reason, as data; what it says is its own speech) → `liw` `_requests_now` (what helping did, learned; nothing moves its body or speaks for it) | **Wired, but only unit-tested** |
| Films from your library | `./hbp setup world --library DIR` → `compose:407` library (alias `library`) → `entry:133` `world.library serve --port 8810` → `WORLD_ARGS --library http://library:8810` → the television → the frame to its vision; `liw:651` `_doing` | **Wired and tested on the deployed path** (was configured wrong: without vision it only heard the film) |
| Activities (ball, the television, books, the radio, the stove, games) | the world's own (`world/realistic/scripts/activities.gd`, `world/world.py`) | **Wired, but only unit-tested** |
| Being named by you ("your name is ...") | `hbp:466` `--owner <your visitor name>` → `liw:742` `named` | **Wired and tested on the deployed path** |
| The mirror test (`/embodied`) | needs sight: `brain/eval/embodied.py:167` `mark_test` | **Wired and tested on the deployed path** (was configured wrong: no vision) |
| `live.py --autonomous` (a conversation left alone) | `live.py:173` `AutonomyLoop` on the session → `live.py:205` `drive` → `brain/autonomy/loop.py:167` `unprompted` | **Wired and tested on the deployed path** (was documented but not reached) |

### Its nights

| Capability | Deployed path | Status |
|---|---|---|
| The night window and its phases | `liw:768` `_night` (`--window`, 01:00–05:00 in the house's time, `TZ=Europe/Oslo`) → `liw:783` `_phases`: diary, relive, consolidate, practice, tune, connect, improve | **Wired and tested on the deployed path** (the window; the phases in `tests/test_night.py`, `test_embodied_night`) |
| Consolidation, practice and tuning on ordinary text | `liw` `text_root(corpora)` → `brain/agency/sleep.py:475` | **Wired and tested on the deployed path** (was configured wrong: no text fetched) |
| The growth budget, measured at the start and each night | `run_life.py:115`, `liw:839` → `brain/growth` `measure` | **Wired, but only unit-tested** |
| `./hbp grow`'s plan, read at night | `hbp:1753` `cmd_grow` (as the life, on `checkpoints/life.pt`) → `brain/agency/night.py:319` `tune_phase(checkpoint=...)` → `brain/growth/owner.py:53` | **Wired, but only unit-tested** |
| Its weaknesses survey reads its body and memory batteries | `liw:854` → `brain/agency/improve.py:1306` `register_standard_probes` → `:1014` `_survey` → `brain/eval/probes.py:45`, `:85` | **Wired and tested on the deployed path** (was built but not reached) |
| The night's rows in the research record | `liw:910` `_recorded_phase` → `brain/research/capture.py:709` `night` | **Wired, but only unit-tested** |
| The writer's night (night reports, a welfare pause lifted on the next night) | `hbp:422` `HBP_NIGHT_WINDOW` → `compose:130` → `brain/research/record.py` | **Wired and tested on the deployed path** (was configured wrong when the night was moved) |
| The daily battery at 05:30 | `entry:38-40` `clock.py --at 05:30` → `brain.research.protocol battery` (its rows through the life's research API) | **Wired, but only unit-tested** |

### Research and safety

| Capability | Deployed path | Status |
|---|---|---|
| The record's one writer, and its socket | `compose:56` `HBP_RECORD_SOCKET` → `brain/research/capture.py` `--research-socket` (`brain/research/recorder.py:172`) → the `record-sock` volume, read-only in the life → `compose:117` writer → `entry:53` `brain.research.recorder --socket` (no network) | **Wired and tested on the deployed path** |
| Daily anchors, and the weekly walk | `compose:341` record-jobs → `brain.research.anchor push --ssh hbp-anchor@anchors` → the door's relay (47422, `deploy/container/provision.py:213`) → `compose:480` anchors (2222) | **Wired and tested on the deployed path** |
| Welfare rules and the pause, `./hbp resume` | `entry:53` writer `--welfare-config` (`~/.config/hbp/welfare.toml`) → `brain/research/welfare.py`; `hbp:1746` `cmd_resume` → `recorder resume` as you, through the writer's socket | **Wired, but only unit-tested** |
| Participants and consent, withdrawal | `hbp:2163` `participants` (as the record's account), `hbp:2236` `withdraw` (two passes, the life stopped) | **Wired, but only unit-tested** (end to end in `tests/test_containers.py` where Docker runs) |
| Visitors and their join tokens; your own | `hbp:2395` `ensure_owner` → `owner.token`; `visitors.json` → `hbp:2199` `./hbp visitors --install` → `provision.py:268` → `world.sh --visitors-file` | **Wired, but only unit-tested** (end to end in `tests/test_containers.py`) |
| A token refused, said one way | `world/join_tokens.py` `refused_for_token` in `world/client.py`, `realistic_client.py`, `visitor.py`, `server.py` | **Wired, but only unit-tested** (one function now) |
| The door and the internal networks | `hbp:485` `door_conf`; `compose` networks `life`, `page`, `record`, `relay` internal | **Wired and tested on the deployed path** |
| The web relay and the gateway on the gateway PC | `hbp:583` `gateway_toml`; `deploy/compose.gateway.yaml`; `hbp:2105` `pair gateway` | **Wired and tested on the deployed path** |
| `./hbp offline` | `hbp:3453` `cmd_offline`, `hbp:3390` `offline_rules` | **Wired, but only unit-tested** |

### Places and machines

| Capability | Deployed path | Status |
|---|---|---|
| Norway: the house's time, sun and seasons | `TZ: Europe/Oslo` on every container (`compose:54` and each service); `world/locale.json` read by both worlds | **Wired and tested on the deployed path** |
| The household (Marit, Tobias, Ingrid, Nora) | `world/household.json`; your copy `~/.config/hbp/household.json` → `provision.py:268` → `world.sh --household` | **Wired, but only unit-tested** |
| The people's own models (the person-runner) | `./hbp setup world --people` → `compose:392` people → `entry:136` `world.people_host --world ws://world:8800/ws` | **Wired and tested on the deployed path** |
| The robot bridge, as the robot role | `./hbp setup spark --world robot` / `./hbp body robot` (`hbp` `switch_body`: the owner's configuration and safety file into `~/.config/hbp/robot/`, refused without `[estop] source`; the body change through `brain.embodiment.change_body`, continuity checked by `brain/eval/body_change.py`) → `hbp` `life_env` (`WORLD=robot:/run/hbp-robot/robot.sock`, `--body` the robot's) → `deploy/compose.robot.yaml` (profile `robot`; the life `depends_on` it healthy; `robot-sock` read-only in the life) → `entry: robot` `world.robot.serve` (the configuration checked, the safety layer started, then the socket opened, the life's account alone) ← `liw` `world_factory` `RemoteRobot` (`world/robot/remote.py`); `./hbp check`: `check_robot` | **Wired and tested on the deployed path** (was built but not reached): `test_wiring[spark-in-the-robot-body]`; `tests/test_robot_role.py` (a short life through the simulated robot). On the Spark only: a robot wired to another machine has no bridge yet |
| `./hbp check` | `hbp:3561` `cmd_check`: from the host, then `system_check.py` in your container, then its devices as the life (`hbp:3632`) | **Wired and tested on the deployed path** (was configured wrong: its device checks saw nothing) |
| `./hbp add`, `./hbp status` | `hbp:1946`, `hbp:1606`: the devices from the life's registry and the status its own coordinator writes | **Wired, but only unit-tested** |
| Backup and restore | `hbp:2737` `cmd_backup`, `hbp:2786` `cmd_restore` | **Wired, but only unit-tested** |
| One machine for everything (`./hbp setup all`) | `deploy/compose.all.yaml`: the world and the GPU hosts on the life's network | **Wired and tested on the deployed path** |
| The core across machines: core shards at night (`./hbp add NAME --roles core`) | `deploy/compose.core-shard.yaml` (the `core-shard` service: the GPU, one macvlan network on the cable, no port) → `entry: core-shard` `brain.regionparallel shard --forever`; `deploy/compose.core-life.yaml` (the life on the same link) → the life's `--core-shard/--core-link/--core-address` (`hbp` `life_env`) → `brain/regionparallel/lifecore.py` `night_for` in `live_in_world.py`, `night.py`, `run_life.py` | **Wired and tested on the deployed path** (`test_wiring`: the shard service and the core-link binding only, its process and the life's command line parsed); the night itself across two gloo processes (`test_core_night`); run as a whole stack on two simulated machines in containers, the macvlan link on a veth pair ([rehearsal.md](rehearsal.md#two-machines-and-a-core-shard-in-containers-2526-december-2026)); NCCL and a real cable only on real machines |

### Measures of its self

| Capability | Deployed path | Status |
|---|---|---|
| Whether its self-state changes what it does (the ablation, "causal efficacy") | `entry` battery (`clock.py --at 05:30` → `brain.research.protocol battery`, the standard measures) → `brain/research/batteries.py` `selfstate` → `brain/eval/selfstate.py` `measure` (`neutral_tokens` and another moment's self-state on the same moments; the policy's draws, a permutation test, p < 0.05 and at least 5% of its choices changed) → its `measure` row → `brain/research/milestones.toml` `self_state_drives` and its trajectory; `selfcheck.py` loads the brain and runs it; preregistered: `studies/self-state/plan.toml`, `protocols/self-state.toml` | **Wired, but only unit-tested** (was documented but missing): `tests/test_selfstate.py` (untrained brains at chance, a policy built to read its self tokens above it, deterministic under a seed, `selfcheck.py`, its milestone), `test_research_protocols` (the battery's row in the record, the protocol's three arms on a fork) |

## Open

What is left, and what it would take:

* **The Spark's preset must follow the GPU PC's card.** With the 32 GB card the teacher
  worker serves Qwen3.5-27B and the senses DINOv2-L, which `spark-max` asks for;
  `spark-donor` (the default) asks for the 9B, which no device would host, and the life
  learns without its teacher. `./hbp check` now says so on the Spark. Setting it by itself
  would take `./hbp pair` or `./hbp add` reading the GPU PC's card and writing the
  Spark's preset (that part of `./hbp` is being changed by other work).
* **A robot wired to another machine.** The robot role runs on the Spark, beside the life;
  a robot reachable only from another PC would need the bridge there and a link to the life
  (the door's relay and an authenticated socket), which is not built.
* **The feature hosts are not checked while the life runs.** `system_check.py` cannot
  open the feature port the life holds, so `./hbp check` says to read the life's log
  ("Senses: ..."). The life's feature pool now writes which hosts serve it, and what
  (`features.json` beside the registry), and `./hbp status` shows it ("gpu-pc connected,
  feature host: serves hearing, speaker, vision"); `./hbp check` could read the same file.
* **The battery during its infancy.** The 05:30 battery writes through the life's page,
  which opens only when it moves into real time; a battery due during the first hours
  finds nothing to write to and tries again the next day.
* **Without containers.** `deploy/systemd/hbp-coordinator.service` now stops when the
  life or the night starts (they are their own coordinators); the other units were not
  walked here.
* **The real stack.** `tests/test_containers.py` runs it with Docker; that was not run in
  this pass. Nothing of it has run on the Spark yet.
