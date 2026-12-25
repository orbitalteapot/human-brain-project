# The life's container profiles: the self-change gate's sandbox

The self-change gate tests a change to the being's own code in a sandbox of its own
(`brain/guard/containment.py`): `unshare` makes a user namespace with mount, network, IPC and
PID namespaces in it, mount(8) covers your files with empty filesystems, and the code runs
there with no capabilities at all. Docker's defaults refuse that inside a container, so the
life's container (and only it) runs with what is below: the owner's narrow exception,
`deploy/compose.selfchange.yaml`, on by default on the Spark. Everything else Docker's
defaults give the container stays: its own account, no capabilities, `no-new-privileges`, a
read-only root, its internal network, its volumes.

| File | What it is |
|---|---|
| `seccomp-default.json` | Docker's own default seccomp profile, unchanged: [moby/profiles](https://github.com/moby/profiles) `seccomp/default.json` at tag `seccomp/v0.3.0` (commit `4b8214fc4971e06172938a1f1554ccff6647ee80`, SHA-256 pinned in `seccomp_life.py`) |
| `seccomp-life.json` | the life's: that profile with two rules appended, each saying in its `comment` that it was added and why. Made by `seccomp_life.py`; `tests/test_life_profiles.py` checks it is exactly upstream plus those rules |
| `seccomp_life.py` | the two rules (`ADDITIONS`), and the commands that write the profile, check it, and refresh upstream |
| `apparmor-hbp-life` | the life's AppArmor profile `hbp-life`: Docker's `docker-default` (moby/profiles `apparmor/template.go` at `apparmor/v0.3.1`, as Docker renders it), changed only on the lines marked `hbp:` |
| `refused.py` | tries, in the life's container, what Docker's default refuses (`keyctl`, `bpf`, `kexec_load`, `init_module`, mounting outside a user namespace, ...); `./hbp check` runs it |
| `selfchange_trial.py` | a trial of the gate in the life's container: a one-line change in a throwaway repository, tested contained and kept by itself, or not (the rehearsal's check on the Spark) |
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

## On the Spark

```bash
sudo aa-status | grep hbp-life                     # loaded, enforce
./hbp check                                        # life's seccomp, life's AppArmor, life's /proc,
                                                   # life: the gate's sandbox, life: what Docker's default refuses
./hbp logs life | grep self-change                 # [self-change] containment holds (...): ... (auto)
./hbp as-life --cwd /opt/hbp/code python deploy/container/selfchange_trial.py   # Kept by itself
./hbp as-life python /opt/hbp/code/deploy/container/refused.py                  # all refused
sudo journalctl -k -b | grep 'apparmor="DENIED"' | grep hbp-life                # nothing
```

If the sandbox does not hold under `hbp-life`, the kernel log names what was refused
(`operation="mount"` with its `flags`, `name` and `srcname`): that is the rule to add to
`apparmor-hbp-life`, as narrow as the line shows (`./hbp up` installs and loads it again;
`/etc/apparmor.d/hbp-life` is overwritten from this file). Until then the gate asks you instead of deciding (`propose`), and
`./hbp setup spark --no-self-change-sandbox` leaves both profiles out.

**The GPU: the one thing likely to stop it, not testable here.** The kernel lets a user
namespace mount a fresh `/proc` only where `/proc` is fully visible. NVIDIA's container hook
mounts a tmpfs at `/proc/driver/nvidia` in a container given the GPU (a CDI spec may bind a
file there too), which covers part of `/proc` as Docker's masks do; `systempaths=unconfined`
does not lift it. If that is so on the Spark, the probe says so by name ("... cannot mount a
/proc of its own here: ... /proc/driver/nvidia is mounted over it"), `./hbp check`'s "life:
the gate's sandbox" is red with that reason, and the gate asks you (`propose`), safely, as
before. `tests/test_selfchange_container.py` shows that path with a file over `/proc/meminfo`
standing in for the driver's mount. What would let it hold then, each your decision: the
life's GPU through CDI with a spec that mounts nothing under `/proc`; or the gate's contained
runs in a CPU-only container of their own beside the life, with these profiles and no GPU
(not built); or leaving it at `propose`.
