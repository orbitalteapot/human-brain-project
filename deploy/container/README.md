# The life's container profiles: the self-change gate's sandbox

The self-change gate tests a change to the being's own code in a sandbox of its own
(`brain/guard/containment.py`): `unshare` makes a user namespace with mount, network, IPC and
PID namespaces in it, mount(8) covers your files with empty filesystems, and the code runs
there with no capabilities at all. Docker's defaults refuse that inside a container, so the
life's container and the gate container beside it (and only those two) run with what is
below: the owner's narrow exception, `deploy/compose.selfchange.yaml`, on by default on the
Spark. Everything else Docker's defaults give the containers stays: their own accounts, no
capabilities, `no-new-privileges`, a read-only root, the life's internal network (the gate
container has none), their volumes.

Where the sandbox runs: in the life's own container where its probe holds; else in the gate
container (below, "The GPU"), where that one answers and its own probe holds; else nowhere,
and the gate asks you (`propose`). The life's start, `./hbp check` and
`python -m brain.guard.containment` say which, and why.

| File | What it is |
|---|---|
| `seccomp-default.json` | Docker's own default seccomp profile, unchanged: [moby/profiles](https://github.com/moby/profiles) `seccomp/default.json` at tag `seccomp/v0.3.0` (commit `4b8214fc4971e06172938a1f1554ccff6647ee80`, SHA-256 pinned in `seccomp_life.py`) |
| `seccomp-life.json` | the life's: that profile with two rules appended, each saying in its `comment` that it was added and why. Made by `seccomp_life.py`; `tests/test_life_profiles.py` checks it is exactly upstream plus those rules |
| `seccomp_life.py` | the two rules (`ADDITIONS`), and the commands that write the profile, check it, and refresh upstream |
| `apparmor-hbp-life` | the life's AppArmor profile `hbp-life`: Docker's `docker-default` (moby/profiles `apparmor/template.go` at `apparmor/v0.3.1`, as Docker renders it), changed only on the lines marked `hbp:` |
| `refused.py` | tries, in the life's container, what Docker's default refuses (`keyctl`, `bpf`, `kexec_load`, `init_module`, mounting outside a user namespace, ...); `./hbp check` runs it |
| `selfchange_trial.py` | a trial of the gate where it runs (the self-change gate's own service, `selfchange`): a one-line change in a throwaway repository, tested contained in the gate container and kept by itself, or not (the rehearsal's check on the Spark) |
| `cdi.py` | the life's GPU through CDI: NVIDIA's spec (`nvidia-ctk cdi generate`) without what it mounts under `/proc`, under the life's own kind `hbp.local/gpu` (below, "The GPU"); `write` (as root), `filter`, `check` |
| `hbp-cdi.service` | writes NVIDIA's spec and the life's copy again at every boot, before Docker starts the life (`./hbp setup spark` installs it with a root-owned copy of `cdi.py` in `/usr/local/lib/hbp/`) |
| `LICENSE.moby-profiles` | the Apache License 2.0, under which moby/profiles is published (Copyright The Moby Authors); it covers `seccomp-default.json`, `seccomp-life.json` (a modified copy) and `apparmor-hbp-life` (made from Docker's template) |

## seccomp: what is added, and why

Found by tracing the sandbox's own probe in the life's container with `strace -f` (seccomp
unconfined for the trace only), with Debian trixie's util-linux 2.41 (the default base) and
Ubuntu 24.04's 2.39 (an NGC base), and listing every call Docker's default would refuse a
container without capabilities:

| Added | Why |
|---|---|
| `unshare`, only when `(flags & (CLONE_NEWUSER\|CLONE_NEWUTS\|CLONE_NEWCGROUP\|CLONE_NEWTIME)) == CLONE_NEWUSER` | `unshare --user --map-root-user --mount --net --ipc --pid` is one `unshare(2)` with those five flags. A new user namespace is required; mount, network, IPC and PID namespaces may come with it; UTS, cgroup and time namespaces may not (the sandbox makes none). Without a user namespace the kernel would refuse the others anyway (no `CAP_SYS_ADMIN`) |
| `mount` | util-linux 2.39 mounts everything with mount(2); 2.41 still calls it once, for the propagation change `unshare` makes |
| `fsopen`, `fsconfig`, `fsmount`, `move_mount`, `open_tree`, `mount_setattr` | util-linux 2.41 mounts with the kernel's newer calls: a tmpfs or `/proc` is made with the first three and put in place with `move_mount`; a bind is `open_tree` and `move_mount`; a read-only remount and a propagation change are `mount_setattr` |

Not added: `clone`/`clone3` with namespace flags (util-linux calls `unshare(2)` and then
forks without them; `clone3`'s flags are in memory seccomp cannot read, so it keeps answering
`ENOSYS` and glibc falls back to `clone`), `umount2`, `fspick`, `pivot_root`, `setns` (the
sandbox does not call them). Every mount call still needs `CAP_SYS_ADMIN` in the user
namespace that owns the mount namespace: the life has no capability in its own, and the
sandboxed code none in its (`setpriv` empties every set before it runs), so only the
sandbox's own set-up mounts anything. `refused.py` shows it: under this profile everything it
tries is refused as under Docker's default.

To refresh upstream (a newer Docker's profile):

```bash
python3 deploy/container/seccomp_life.py --fetch seccomp/v0.4.0   # downloads, writes both files
# pin the tag, commit and SHA-256 it printed in seccomp_life.py, then:
python3 deploy/container/seccomp_life.py --check
python -m pytest tests/test_life_profiles.py
```

## AppArmor: hbp-life

`docker-default` with these changes, each marked `hbp:` in the file:

* **`abi <abi/4.0>` and `userns,`**: AppArmor 4 (Ubuntu 24.04, DGX OS) lets a profile grant
  user namespaces to what runs under it; `kernel.apparmor_restrict_unprivileged_userns`
  stays as it is for the rest of the machine. Under ABI 4.0, `network,` no longer covers
  unix sockets and POSIX message queues are mediated, so `unix,` and `mqueue,` are granted by
  name, as ABI 3.0 (`docker-default`'s) granted them. `io_uring` is not: seccomp refuses it.
* **`deny mount,` becomes the sandbox's mounts**: making every mount private (on `/`);
  `tmpfs` (source `none`) anywhere, `proc` only on `/proc/`, binds into the staging area
  `/mnt/**` and the kept Python installation back from `/mnt/keep/**`, read-only remounts
  (mount(2), util-linux 2.39); and `move` (util-linux 2.41 puts each new mount in place with
  `move_mount`, which AppArmor sees as a move; its `mount_setattr` remounts are not mediated).
  No other file system type can be mounted.
* **What Docker masks is refused here instead.** The kernel lets a user namespace mount a
  fresh `/proc` (the sandbox's own, for its own PID namespace) only where a `/proc` is fully
  visible, and Docker's masks over `/proc` (empty files and folders, read-only binds) keep it
  from being so: the life's container runs with `systempaths=unconfined`. `hbp-life` denies
  each path Docker would mask (`/proc/acpi`, `asound`, `interrupts`, `kcore`, `keys`,
  `latency_stats`, `sched_debug`, `scsi`, `timer_list`, `timer_stats`, `/sys/firmware`,
  `/sys/devices/virtual/powercap`, the CPUs' `thermal_throttle`) and writing to what it would
  make read-only (`/proc/bus`, `fs`, `irq`, `sys`, `sysrq-trigger`). On a machine without
  AppArmor these paths are open to read (the life's account cannot write them): `./hbp check`
  says so.

`./hbp setup spark` installs it as `/etc/apparmor.d/hbp-life` (loaded at every boot, before
Docker starts the life again) and loads it with `apparmor_parser -r`, as root (`sudo`);
`./hbp up` and `./hbp update` load it again when it changed. Checked here: it compiles with
Ubuntu 24.04's `apparmor_parser` 4.0.1 (`apparmor_parser -QK -M /etc/apparmor.d/abi/4.0`).
Not loaded anywhere yet: the machine it was made on has no AppArmor.

## The GPU: CDI first, and the gate container where that is not enough

The kernel lets a user namespace mount a fresh `/proc` (the sandbox's own, for its own PID
namespace) only where nothing is mounted over the container's. NVIDIA's legacy container hook
(libnvidia-container: Docker's `nvidia` runtime and its device reservations) mounts a tmpfs at
`/proc/driver/nvidia` in every container it gives the GPU, and `systempaths=unconfined` does not
lift it: with the GPU that way, the life's own sandbox cannot hold. Two layers:

**1. The life's GPU through CDI** (`cdi.py`, `../compose.life-cdi.yaml`). With the Container
Device Interface Docker itself puts in the container exactly what a spec lists. `./hbp setup
spark` checks that the toolkit can generate a spec (`nvidia-ctk cdi generate --help`) and
that Docker reads CDI specs (`docker info --format '{{json .CDISpecDirs}}'` lists its folders;
Docker 25 and newer, with `"features": {"cdi": true}` in `/etc/docker/daemon.json` where it is
not on by default), and then, as root (`sudo`):

* installs this `cdi.py` as `/usr/local/lib/hbp/cdi.py` (root's; the life cannot change it),
* writes NVIDIA's own spec, `nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` (left alone
  where another `nvidia.*` spec in that folder already names `nvidia.com/gpu`: two would
  conflict),
* writes the life's copy, `/etc/cdi/hbp-life.json`, from NVIDIA's spec in JSON: the same device
  nodes, driver libraries, programs, environment and hooks, under a vendor and class of its own
  (`hbp.local/gpu`, so it never collides with `nvidia.com/gpu`), **without** any mount whose
  container path is `/proc` or under it (a tmpfs at `/proc/driver/nvidia`, the driver's
  `params`, `version`, `registry` or a GPU's folder bound back), without any device node there,
  and without a hook that mounts there: NVIDIA's `disable-device-node-modification` (newer
  toolkits; it binds a changed `/proc/driver/nvidia/params` over the driver's, so that the
  driver in a container does not try to make device nodes: the life has no capability to make
  one anyway) and any hook whose arguments name a path under `/proc`,
* installs and enables `hbp-cdi.service` (where systemd runs), which does the last two again at
  every boot before Docker starts the life: a driver update renames the libraries the spec
  names, and a spec naming the old ones would keep the life's container from starting.

`./hbp setup` prints what was left out. The life then asks for `hbp.local/gpu=all`, under
`runc` (not NVIDIA's runtime, which a machine may have as Docker's default, and whose hook
would mount over `/proc/driver/nvidia` again), with `NVIDIA_VISIBLE_DEVICES=void` should that
runtime run all the same. `./hbp up` and `./hbp update` write the spec again when a file it
names is gone or `cdi.py` changed; `./hbp check` ("life's GPU") says which files are gone.
Where CDI is not there (no `nvidia-ctk cdi`, Docker without CDI, `sudo` refused, the toolkit
failing), the life keeps NVIDIA's runtime reservation (`../compose.life-gpu.yaml`), and
`./hbp setup`, `./hbp up` and `./hbp check` say why; `--no-gpu-cdi` chooses that yourself. The
other machines' GPU containers keep the runtime (`../compose.gpu.yaml`): they make no
namespaces of their own, so its mount over `/proc` costs them nothing, and it needs no spec.

**2. The gate container** (`brain/guard/sidecar.py`, compose service `gate`). Wherever the
life's own sandbox still does not hold (CDI not there, or anything else over its `/proc`), the
gate's contained runs go to a container beside the life: CPU only, no GPU, `network_mode:
none`, these same seccomp and AppArmor profiles and `systempaths=unconfined`, its own account
`hbp-gate` (10005), no capabilities, `no-new-privileges`, a read-only root. It runs this
image's code (root's), not the life's clone. Of the life's it has two volumes: `gate-stage`
(read-only: what the life stages for a run, a copy of the changed code; the stage is setgid
`hbp-gate`, so what the life puts there is that group's to read, 0640) and `gate-sock` (its
Unix socket; the life mounts it read-only, so it can connect, not replace it). No record, no
token, not the life's home, not its code's history. Its socket answers the life's account
alone (`SO_PEERCRED`, read before a byte of the request), and refuses every other (tested: its
own, the record's, root). A job: its name in the stage, the command, an environment from an
allow-list (thread counts and Python's own switches; `LD_PRELOAD`, `PATH` and the rest are
dropped and said), a `/tmp` size (at most 4 GiB) and a time limit (at most two hours). The gate
container copies the job into its own private tmpfs without following a link, runs it with
`containment.run`, exactly the work the life would run, and answers with the exit status and
the last 256 KiB of each output stream. One job at a time; nothing runs unless its own probe
holds; the box there sees neither the stage, nor its work space, nor its socket, nor this
image's code. The container has 16 GiB of memory (with its tmpfs), 4 CPUs, 2048 processes and
no core dumps (`gate_memory`, `gate_cpus` in `hbp.json`).

A change tested there is kept as one tested in the life's container: the gate commits it to
the life's clone under `Self-change`, and its commit and record say `passed the whole test
suite, contained in the gate container`. Its helpers are not run there: a helper it approves
itself needs the life's own sandbox, and waits for you without it.

## On the Spark

```bash
sudo aa-status | grep hbp-life                     # loaded, enforce
ls -l /etc/cdi/hbp-life.json /usr/local/lib/hbp/cdi.py; systemctl is-enabled hbp-cdi   # CDI: written, enabled
./hbp check                                        # life's seccomp, life's AppArmor, life's /proc, life's GPU,
                                                   # life: its own code, life: its helpers' sandbox,
                                                   # self-change: where it is tested, self-change gate,
                                                   # life: what Docker's default refuses, gate container,
                                                   # gate: its sandbox, ... refuses, gate: who may ask
./hbp logs life | grep self-change                 # [self-change] ... in the gate container, is kept by the gate (auto)
./hbp as-life grep ' /proc/' /proc/self/mountinfo  # through CDI: nothing of NVIDIA's (no /proc/driver/nvidia)
./hbp compose run --rm --no-deps -T selfchange run python /opt/hbp/code/deploy/container/selfchange_trial.py  # Kept by itself
./hbp as-life python /opt/hbp/code/deploy/container/refused.py                  # all refused
./hbp compose exec -T gate python /opt/hbp/code/deploy/container/refused.py     # all refused
sudo journalctl -k -b | grep 'apparmor="DENIED"' | grep hbp-life                # nothing
```

If the sandbox does not hold under `hbp-life`, the kernel log names what was refused
(`operation="mount"` with its `flags`, `name` and `srcname`): that is the rule to add to
`apparmor-hbp-life`, as narrow as the line shows (`./hbp up` installs and loads it again;
`/etc/apparmor.d/hbp-life` is overwritten from this file). Until then the gate asks you instead
of deciding (`propose`), and `./hbp setup spark --no-self-change-sandbox` leaves both profiles
(and the gate container) out.

Which path is in use: through CDI, the life's own sandbox should hold ("self-change: where it
is tested": in the life's own container). If it does not, and the probe says "... cannot mount
a /proc of its own here: ... is mounted over it", something still covers its `/proc` (`./hbp
as-life grep ' /proc/' /proc/self/mountinfo` names it; a toolkit hook the filter does not know
yet, lxcfs); the gate container then takes the runs ("in the gate container"), and that line is
worth a rule in `cdi.py`. If "life's GPU" says NVIDIA's runtime, the gate container takes them
by design. `tests/test_selfchange_container.py` shows both paths with a file over
`/proc/meminfo` standing in for the driver's mount, and the CDI path with a stand-in for
NVIDIA's spec.
