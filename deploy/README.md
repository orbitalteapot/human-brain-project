# Units and cron entries for the life

Installed per machine as `docs/setup.md` says, step by step. Paths assume the repository
at `~/human-brain-project` with a virtual environment in `.venv`; edit `life.env` (copied
to `~/.config/hbp/life.env`) rather than the units.

| File | Machine | What it runs |
|---|---|---|
| `systemd/hbp-life.service` | DGX Spark | `run_life.py`: its infancy (days 0-2, accelerated), then real time in the realistic world, asleep 01:00-05:00 (the night runs inside it) |
| `systemd/hbp-coordinator.service` | DGX Spark | the device coordinator (enrolled devices: teacher host, aux brains) |
| `systemd/hbp-battery.service` + `.timer` | DGX Spark | the daily battery at 05:30: the standard measures on a fork of the newest checkpoint, on the CPU at the lowest priority, its measure rows into the life's record (`docs/research/protocols.md`) |
| `systemd/hbp-research-page.service` | DGX Spark | the read-only research page on port 8090 (sessions, reports, exports, the chain's verdict), with `--allow-identified` as the owner decided: names only when a request asks (`docs/research/analysis.md`) |
| `systemd/hbp-night.service` + `.timer` | DGX Spark | `night.py` at 00:55 for a brain that talks but does not live in a world; it does nothing while `hbp-life` runs |
| `systemd/hbp-world.service` | world PC (Linux) | the Godot world server, with a display for the being's eyes; `WORLD_ARGS` in `~/.config/hbp/world.env` adds options (`--asr http://<gpu-pc>:8300/v1`) |
| `systemd/hbp-features.service` | GPU PC | a feature host (DINOv2, Whisper) |
| `systemd/hbp-teacher.service` | GPU PC | the teacher host (Qwen3.5-9B in 4-bit) |
| `systemd/hbp-asr.service` | GPU PC | the ASR host (Whisper large-v3-turbo): visitors' microphone speech into words for the world (`--asr`) |
| `cron/hbp.cron` | DGX Spark | the same as cron entries, for a machine without systemd user units |
| `life.env.example` | DGX Spark | every setting the units read |
