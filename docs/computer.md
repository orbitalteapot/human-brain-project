# Its computer: looking things up on the internet, read-only

The being has a computer on the study desk. When it sits there and opens it, it may look
things up on the live internet: search, and read pages as text. That computer is the only
way anything of the system reaches the internet, and only for reading. The life, its
world, the people's models and the code it writes for itself stay on the home network, as
before.

What the owner decided:

| | |
|---|---|
| What it reaches | the live internet, read-only: searching, and reading pages as text |
| Which sites | the open web, with safe search, and a blocklist the owner can extend |
| When | whenever it is at its computer, with no permission asked for each look-up |
| During research sessions | available too; the record shows each look-up, and a protocol may switch it off |
| What is kept | every look-up, in the research record |

## How it works

```
 the being (hbp-life)                       hbp-web                         hbp-searxng
 ┌──────────────────────────┐  Unix socket  ┌──────────────────────┐  Unix   ┌──────────┐
 │ Mind: use_tool           │──────────────▶│ web gateway          │────────▶│ SearXNG  │──▶ search engines
 │   look_up / open_page    │ SO_PEERCRED:  │ names stripped,      │ socket  │ safe     │
 │ (only at its computer)   │ the life and  │ private refused,     │         │ search 2 │
 │                          │ the owner     │ blocklist, robots,   │──────────────────────▶ public web pages
 │ Action.page ─▶ the world │               │ limits; audit log    │  (GET, text only)
 └──────────┬───────────────┘               └──────────────────────┘
            │ ws (home network only)
 ┌──────────▼───────────────┐
 │ the world: the screen    │  Media(source="computer") ─▶ it reads it like a book
 └──────────────────────────┘
```

1. **It sits at the desk and opens the computer** (`sit` `desk`, then `open` or `touch`
   `computer`; in both worlds). The computer is open for whoever sits at it; standing up,
   leaving, falling asleep or leaving the world closes it. While it is open, its
   observation carries the screen, `Media(source="computer")`: nothing yet (the screen
   waiting for a look-up), or the page on it.
2. **Its Mind may take a look-up.** While the screen is in its observation, its toolbox
   has two more tools, and only then: `look_up(query)` and `open_page(link)` (a number from
   the screen, a search result or a link `[n]`, or an address). A look-up is the Mind's
   `use_tool`, chosen by its policy like any of its actions: in a conversation (someone
   asked it something), or on its own while it sits there with nothing asked of it and
   the page read through (`Mind.browse`, at most once a minute). The query is its voice's,
   which proposes the call from the catalogue; with no voice it is what it was asked, or
   what it wonders about: the least familiar words of what it heard and read lately
   (curiosity), else the goal it is pursuing (its want). Alone with a results page and no
   voice, it opens the next result it has not opened.
3. **The gateway does the look-up** (`world/web_gateway.py`), under its own rules (below),
   while the being goes on living. The look-up is asked on a thread of its own, so the
   world's tick never waits for the internet (a page may take the gateway 20 s): the tool
   answers the Mind at once ("your computer is looking up 'how clouds form': the results
   will be on its screen"), and the being keeps seeing, hearing, moving and talking. One
   look-up at a time: asked for another meanwhile, "your computer is still busy".
4. **The answer goes on its screen**, on the first tick after it comes back: its `web` row is
   written then (on the life's thread), and the life sends the page with its next action
   (`Action.page`: title, text, address); the world puts it on the screen of the computer
   it sits at, if that one is open. It reads it there like a book — a screenful (900
   characters) at a time, turning at reading pace, the same way a book's page reaches its
   senses ("page: ..." a few words a tick, `brain/embodiment/activities.py`) — and it is
   kept in its life memory as something it read (`brain/memory/recollection.py`), so it
   remembers it. The owner, visitors and replay see the same screen (the realistic world
   draws the page on the monitor; both worlds' snapshots carry it). The world says so ("your
   computer shows ..."): the answer arrives as that event and in the observation after it.
   A refusal arrives the same way, as a short page that says why. An answer that comes back
   after it left the desk, or after a protocol switched its connection off, is recorded and
   not shown; a life that closes with a look-up under way waits for it (at most 25 s) and
   otherwise writes its row as unanswered.

The world never reaches the internet: it shows what the life gives it.

**In a robot body** (`docs/robot.md`, "Its computer") the bridge handles it the same way:
sitting with the computer it sees within reach, `open` switches the bridge's screen on, the
page goes on it with the next action, and the observation carries it, at reading pace. A
real screen at the desk shows the same when the robot's configuration names one
(`[computer] screen`). Nothing moves for it, and the bridge never reaches the internet.

## The gateway's rules

| | |
|---|---|
| Who may ask | the life's account (`hbp-life`) and the owner's, read from the socket (`SO_PEERCRED`); anyone else is refused before a byte is read |
| Search | the house's own SearXNG, JSON API, `safesearch=2` (strict) with every query; results on the blocklist are dropped; 10 results |
| Pages | HTTP `GET` only; https preferred (an address without a scheme is tried as https first), http allowed; HTML and plain text only (a PDF is refused: there is no reliable standard-library way to read one) |
| Never | cookies (none sent, none kept), JavaScript (never run), forms, posting, uploads, logins, downloads of anything to run |
| As text | the title; headings as `#` lines; paragraphs and list items; every link as a numbered reference `[n]`, its address in a list the being can `open_page` next; scripts, styles, forms, frames passed over |
| Addresses refused | loopback, private (RFC 1918), link-local, `100.64.0.0/10` (carrier NAT and the house's private overlay), multicast, reserved, documentation and benchmarking ranges, Teredo and 6to4, IPv4-mapped and NAT64 addresses of any of those, the home network, and the owner's own list (`refuse`: the house's public address, say) |
| How | a name is resolved once; every address it resolves to is checked (one private address refuses the name: DNS rebinding); the connection is made to a checked address, never to the name again; every redirect is checked the same way, 5 at most |
| Names | `resolver = "system"` (default): this machine's resolver, systemd-resolved's stub where there is one; without it, `"resolv.conf"` (the gateway asks the nameservers there itself) or a list of DNS servers (`["9.9.9.9", "149.112.112.112"]`). Its own DNS client asks over UDP (TCP when the answer is cut) from a random port with a random id, takes only the asked server's answer to the very question, follows CNAMEs (8 at most), within 5 s; every address it is told is checked as above |
| Ports | 80, 443, 8080, 8443; no user name or password in an address |
| Limits | 2 MB read of one page (the rest cut, and said so), 200,000 characters of text kept, 20 seconds a look-up |
| Blocklist | `world/web-blocklist.txt` (shipped: adult content) and `/etc/hbp/web-blocklist.txt` (yours): `example.com` (and its subdomains), `.suffix`, `keyword:word`; read again when either changes |
| robots.txt | respected (RFC 9309: missing allows all; unreadable because the server failed allows nothing) |
| Rate | a safety valve only, 120 look-ups a minute (you chose free use) |
| Audit | its own log (`/var/lib/hbp-web/web.jsonl`), which the being's code cannot write: each look-up, who asked, what left the house, refused and why, how much came back and its SHA-256; never the page's text |

A refusal is not an error: it comes back as a result with its reason ("192.168.1.1 is a
private address: the home network: it reads the public web only", "it is a PDF: the
computer reads web pages as text only"), the being reads it, and the record keeps it.

## Privacy: what leaves the house

Before a search or an address leaves the house, the gateway strips from it
(`world/web_privacy.py`):

* **names**: everyone in the participants registry (the owner, researchers, guests, the
  household), the household file's, and your own list (`/etc/hbp/web-names.txt`: your full
  name, the family's) — each word of a name of several words too; a forgotten person's
  name is in none of them;
* **email addresses**;
* **phone numbers** (nine digits or more, or seven or more starting with `+`, `(` or `0`;
  years and dates stay).

Each becomes a neutral word ("someone", "an email address", "a phone number"). The reply
says whether it happened (`sanitised`) and how many of each (`removed`), never what; both
go into the record. In an address, the path, query and fragment are cleaned, never the
site's name. The rules lean towards removing: a false match costs a search a word.

On the Spark the gateway cannot read the record's folder, where the registry is:
`hbp-web-names.service` writes the registry's and the household's names into a names-only
file it can read (`/run/hbp-web-names/names.txt`) at boot and whenever the registry changes
(`hbp-web-names.path`), so a withdrawn person's name leaves it at once.

What the outside world does see: the house's public address, the pages read, and the
searches as SearXNG passes them on to the search engines (without cookies, and without
the names above). Choose the engines in `/etc/hbp/searxng/settings.yml` accordingly.

## What it can and cannot do

It **can**, at its computer: search; read any public page that is HTML or text, not
blocked and not disallowed by robots.txt; follow a link by its number; read pages as long
as it likes, and as many as it likes (up to the safety valve).

It **cannot**: reach the internet from anywhere but its computer (its own unit allows home
addresses only, and its look-ups are the gateway's to make); reach anything in the house
through the gateway; log in anywhere, fill in a form, post, upload, download a file to
run, keep a cookie, run a page's scripts; read PDFs, images or video; search without safe
search; change the gateway, the sanitiser, the blocklist or their units
(`brain/guard/selfchange.py`: "it keeps it safe online"). Its own look-up tool
(`brain/agency/computer.py`) is its to change — within what the gateway allows.

**Its own self-written code** still never reaches the internet: helper tools run without
network (`brain/agency/tools.py`), and code it commits runs as `hbp-life`, whose unit
allows home addresses only. The gateway lets `hbp-life` ask for pages, and that is all it
can do with it: the same rules apply whoever asks.

## Research

Every look-up is a `web` row in the record (`brain/research/record.py`):

| field | |
|---|---|
| `op` | `search` or `open` |
| `query` | the search as it asked it (sealed: it may name someone; forgotten with them) |
| `url` | the page (sealed) |
| `title` | the page's title (sealed, as every title) |
| `results` | how many results came back |
| `chars`, `sha256` | how much text it read, and the SHA-256 of that text |
| `refused`, `reason` | whether the gateway refused, and why |
| `sanitised`, `removed` | whether names, emails or phone numbers were taken out before it left the house, and how many of each |
| `truncated`, `at_computer` | the page was cut at the limit; it was at its computer when it asked |
| `shown`, `seconds` | whether the answer reached its screen (not after it left the desk or the connection was switched off); how long the gateway took |

The text itself is not in the record: it is in the being's life memory (what it read),
and the `sha256` lets anyone check a copy they fetch later against what it read. Reading
its browsing:

```bash
python - <<'PY'                       # every look-up, in order (--root's folder: research/)
from brain.research.record import rows
for r in rows("research", kinds=["web"]):
    d = r["data"]
    print(r["t"], r.get("session") or "-", d["op"], d.get("query") or d.get("url"), d.get("title", ""),
          "REFUSED: " + d["reason"] if d.get("refused") else f"{d.get('results', d.get('chars'))}",
          "(names stripped)" if d.get("sanitised") else "")
PY
```

A session's rows show whether it looked anything up during the session; its `world` rows
show it sitting down, opening the computer and leaving it.

**A protocol may switch it off** for its session (`brain/research/protocol.py`):

```toml
[[steps]]
do = "computer"
on = false          # its computer's connection, for this session
```

Look-ups are then refused ("a research protocol switched its computer's connection off for
this session"), each still a `web` row, until a step switches it on again (`on = true`) or
the session ends, however it ends. The computer itself still opens; only its connection
is off.

Researchers are told in the consent form that its searches are logged and that names are
stripped from them (`docs/research/consent.md`).

## Setting it up (the Spark)

**In containers** (the way: [setup.md](setup.md)) there is nothing to do: `./hbp up` on the
Spark starts the gateway (`gateway`, account 10003) and the house's SearXNG (`searxng`,
SearXNG's own image, pinned), sharing one network namespace whose firewall lets them reach
the public internet only (`web-net`, `deploy/container/fence.py`: the same ranges as the
unit's `IPAddressDeny`); SearXNG listens on a Unix socket in a volume only the gateway
mounts, safe search strict, JSON on (`deploy/searxng/settings.yml`, with a secret key of its
own). Your names and blocklist: `~/.config/hbp/web-names.txt` and `web-blocklist.txt`, then
`./hbp up`. Ask it yourself: `./hbp owner python -m world.web_gateway search "how do clouds
form"`; `./hbp check` probes its wall. The registry's names reach it through `web-names`,
which writes them again whenever the registry changes.

**Without containers** the gateway runs beside the life, as its own account; SearXNG on the
same machine, on a Unix socket only the gateway's account can open.

```bash
sudo deploy/accounts.sh --owner $USER --install-units     # makes hbp-web, /etc/hbp/web-gateway.toml,
                                                           # web-blocklist.txt and web-names.txt
sudo deploy/searxng/install.sh                             # SearXNG in its own venv, no Docker
sudoedit /etc/hbp/web-names.txt                            # your names, your family's (one a line)
sudoedit /etc/hbp/web-blocklist.txt                        # sites you add to the blocklist
sudo systemctl enable --now hbp-searxng.service hbp-web-names.path hbp-web-names.service \
    hbp-web-gateway.service
sudo systemctl restart hbp-life.service                    # its unit points it at the gateway
python -m world.web_gateway search "how do clouds form"    # as yourself (the owner may ask too)
python system_check.py --role spark                        # "web gateway", "web: private", "searxng"
```

* **The gateway** (`deploy/systemd/system/hbp-web-gateway.service`): `User=hbp-web`,
  `ProtectSystem=strict`, `ProtectHome=yes`, `NoNewPrivileges`, no access to the record,
  the life's folders or their settings; `IPAddressDeny` for the private and home ranges
  as a second wall behind its own checks (allowing only systemd-resolved's stub resolver,
  `127.0.0.53`). **Without systemd-resolved** (a plain `/etc/resolv.conf`): give the gateway
  DNS servers in its settings, `resolver = ["9.9.9.9", "149.112.112.112"]` (public ones:
  nothing to allow), or `resolver = "resolv.conf"` and allow your resolver's address (the
  router's) with `sudo systemctl edit hbp-web-gateway` (`[Service]`,
  `IPAddressAllow=192.168.1.1/32`). `python -m world.web_gateway resolver` says where names
  go and the exact line to allow, and the gateway says the same at start. Avoid allowing a
  resolver on this machine other than the stub: the wall would then let it reach every
  service on that address. SearXNG resolves the search engines' names itself: its unit
  (`deploy/searxng/hbp-searxng.service`) allows the stub too, and without systemd-resolved
  needs the same allowance. Settings: `/etc/hbp/web-gateway.toml`
  (`deploy/web-gateway.toml.example` says every one).
* **SearXNG** (`deploy/searxng/`): `install.sh` makes the account `hbp-searxng`, clones
  SearXNG into `/srv/hbp/searxng/searxng-src` (`--ref` for a commit you checked), builds
  its venv there with uWSGI, writes `/etc/hbp/searxng/settings.yml` (safe search strict,
  JSON on, a reasonable set of general and reference engines, no metrics, a secret key of
  its own) and `uwsgi.ini` (HTTP on `/run/hbp-searxng/searxng.sock`, mode 660, no request
  log), puts `hbp-web` in its group (and not `hbp-life`), and installs
  `hbp-searxng.service` (`deploy/searxng/`), which reaches the public internet only. It needs a C compiler
  and Python headers (it installs them with apt).
* **On another home PC** instead (the world PC): run `install.sh` there, change
  `uwsgi.ini` to `http-socket = <its address>:8888`, set `searxng =
  "http://<its address>:8888"` in the gateway's settings, and allow that address in the
  gateway's unit. Then the life could also reach that port itself (it may reach the home
  network), and search without the sanitiser: stop it on the Spark with a rule by account,
  e.g. `nft add rule inet filter output meta skuid hbp-life ip daddr <its address> tcp
  dport 8888 drop`. On the Spark, on the socket, nothing of the sort is needed.
* **Single-user setups** (no `hbp-*` accounts): run the gateway as yourself with the same
  settings, `life_user = ["<you>"]` and `names = ["research/participants.json",
  "world/household.json", ...]`, and give the life `--web-socket` (or `HBP_WEB_SOCKET`):

  ```bash
  python -m world.web_gateway serve --config ~/.config/hbp/web-gateway.toml --socket ~/.config/hbp/web.sock
  python run_life.py ... --web-socket ~/.config/hbp/web.sock
  ```

  The rules are the same; what is lost is the wall between accounts (code it commits runs
  as you, and you may reach the internet).

Without a gateway its computer still opens; its look-ups are refused ("its computer has no
connection"), and the record says so. A fork's computer (a protocol's copy of the life) takes
`$HBP_WEB_SOCKET` too, else the gateway's own socket, `/run/hbp-web/web.sock`, when it is
there (`docs/research/protocols.md`, "Forks").

**What was tested here** (`tests/test_computer.py`, no real internet: every server a fake on
loopback, reached through a resolver and an allow-list given to the gateway for the test,
every other private address still refused): reading pages, refusals of every private
range and of a name resolving into the house, a redirect into the home network, size and
time limits, no cookies, the blocklist, robots.txt, safe search sent to SearXNG, the
sanitiser, names resolved without systemd-resolved (a fake DNS server: UDP, TCP for a cut
answer, CNAMEs, a dead server passed over, a guessed answer ignored, every address still
checked; resolv.conf read as the C library reads it; the start-up note and the unit's wall
agreeing), a third account refused at the socket, the being using its computer in the
reference world, a slow gateway that never holds up its world's tick (the answer arriving
later, its row then, not shown once it left the desk, written as unanswered when its life
closes first), the robot bridge's computer (`tests/test_robot_bridge.py`), its `web` rows
sealed and forgettable, the protocol step, the protected
paths, the system check, and the Godot computer's screen (its text and, rendered, its
light). **Not tested here**: SearXNG itself, `install.sh` and the units on a real machine
(no internet in this development environment): check them with `system_check.py` once
installed.
