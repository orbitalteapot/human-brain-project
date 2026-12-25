# Its computer: looking things up on the internet, read-only

The being has a computer on the study desk. When it sits there and opens it, it may look
things up on the live internet: search, and read pages as text. That computer is the being's
only way to the internet, and only for reading. The life, its world, the people's models and
the code it writes for itself stay on the home network, as before. The one other thing that
leaves the house is not the being's to use: at night, the writer of its code changes on the
gateway PC sends the Anthropic API the code a change is for, its test output and the
weakness it is for, sanitised ([self-change.md](self-change.md#who-writes-its-code-changes)).

What the owner decided:

| | |
|---|---|
| What it reaches | the live internet, read-only: searching, and reading pages as text |
| Which sites | the open web, with safe search, and a blocklist the owner can extend |
| When | whenever it is at its computer, with no permission asked for each look-up |
| During research sessions | available too; the record shows each look-up, and a protocol may switch it off |
| What is kept | every look-up, in the research record |
| Where it runs | on one of your PCs, the 32 GB GPU PC by default, not the Spark: the Spark and the other machines are cut off the internet after set-up ("Where it runs", below) |

## How it works

```
 ── the Spark (no internet) ─────────────────────────────    ── the gateway PC (the 32 GB GPU PC) ──────────
 the being (hbp-life)          web-relay (hbp-web)              web-net: the public internet only
 ┌───────────────────────┐Unix ┌─────────────────────┐  door   ┌──────────────────────┐ Unix ┌──────────┐
 │ Mind: use_tool        │────▶│ names, emails and   │────────▶│ web gateway          │─────▶│ SearXNG  │──▶ engines
 │  look_up / open_page  │sock │ phones stripped,    │ TLS 1.3 │ the Spark's address  │ sock │ safe     │
 │ (only at its computer)│SO_  │ your blocklist,     │ with a  │ alone; private       │      │ search 2 │
 │                       │PEER │ home addresses      │ pre-    │ refused, blocklist,  │──────────────────▶ web pages
 │ Action.page ─▶ world  │CRED │ refused; audit log  │ shared  │ robots, limits; no   │ (GET, text only)
 └──────────┬────────────┘     └─────────────────────┘ key     │ query in its log     │
            │ ws (through the door, home network only)  :47480 └──────────────────────┘
 ┌──────────▼────────────┐
 │ the world: its screen │  Media(source="computer") ─▶ it reads it like a book
 └───────────────────────┘
```

On one machine (`./hbp setup all`), or with the gateway on the Spark itself (`./hbp setup
spark gateway`), there is no relay: the life asks the gateway on its socket directly, as the
picture had it before.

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
   while the being goes on living. Its client asks the gateway's socket on the Spark, where the
   web relay answers: it strips the names there and asks the gateway PC ("Where it runs"). The look-up is asked on a thread of its own, so the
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

## Where it runs

**On one of your PCs, not the Spark** (your decision): the 32 GB GPU PC by default, which
runs only frozen models (the feature and teacher hosts) and keeps nothing of the being's. Not
the world PC: it holds the world, the household's memories and the visitors file. So the
Spark, the world PC and the rest of the GPU PC can be cut off the internet once they are set
up (setup.md, "Cutting the machines off"), and the one machine with a way out holds as
little as can be.

| | |
|---|---|
| **The gateway PC** (`./hbp setup gpu gateway --join CODE`; the role `gateway`, which any machine can take) | `web-net`, `gateway`, `searxng`, as before: one network namespace whose firewall (`deploy/container/fence.py`) lets them reach the public internet and never the house. One port more, **47480**, published from that namespace (`deploy/compose.gateway.yaml`): the firewall lets the Spark's address alone reach it and the namespace answer that connection and nothing else (it still cannot open one to the house, the Spark included); the gateway closes any other address's connection before it reads a byte; the Spark's must complete a **TLS 1.3 handshake with a pre-shared key** (the device links' handshake, `brain/distributed/transport.py`: no certificates, forward secrecy, a wrong key or identity fails it). Then the gateway's own requests (`search`, `open`, `status`), under every rule below (`world/web_remote.py`) |
| **The Spark** (`./hbp setup spark --gateway gpupc`) | `web-relay` (the gateway's account, 10003) answers on the gateway's own socket, `/run/hbp-web/web.sock`, exactly as the gateway did: the life's account and yours (`SO_PEERCRED`), anyone else refused before a byte is read. It strips the names, emails and phone numbers **on the Spark** (the same sanitiser and name sources: the registry's names through `web-names`, the household's, `web-names.txt`), refuses your blocklist and literal home addresses itself, keeps the audit log on the Spark as before, and asks the gateway PC for the rest. It sits on an internal network of its own; its one way out is the door |
| **The door** | one more upstream: on the relay's network only, port 47480, to the gateway PC's address and that port (and 47481 beside it, for the code relay to the code writer). The life's network has no route there: the life reaches the gateway PC only by asking the relays on their sockets. The door now reaches the world PC, the anchors' machine and the gateway PC, and nothing else |
| **The key** | `./hbp pair gateway` on the Spark makes it (32 random bytes and an identity) and prints a join code that carries it with the Spark's address (the one the gateway PC will see it come from); `./hbp setup gpu gateway --join CODE` there keeps it. Each machine's copy: `~/.config/hbp/gateway.key` (yours, 0600) and, through `./hbp up`, `/etc/hbp/gateway.key` in the relay's or the gateway's settings volume (root's, its group's to read). Both read it again at every connection: `./hbp pair gateway --new`, then `--join` there and `./hbp up` on both, changes it with no other restart |
| **What stays the same** | the life's client (`brain/agency/computer.py`) and its socket; look-ups asynchronous; every `web` row in the record, sealed; names, emails and phones stripped before anything leaves the Spark (and again on the gateway PC, with the household's names and any list you put there); every SSRF rule (private addresses, DNS rebinding, redirects, ports, schemes, credentials), the blocklist, robots.txt, safe search, the limits |

**What the gateway PC holds**: the key and the Spark's address, the gateway's settings
(`web-gateway.toml`: `listen`, `listen_from`, `audit_detail = "minimal"`), the blocklist (the
shipped one and `web-blocklist.txt` there), SearXNG's settings with its secret key, and the
image's code. Not the registry, not the participants' names (they are stripped on the
Spark), not the record, not the being.

**The gateway PC also hosts the writer of its code changes**, when you give it an Anthropic
API key and a model (`./hbp setup gateway --code-writer-key-file PATH --code-writer-model
MODEL`; [self-change.md](self-change.md#who-writes-its-code-changes), [setup.md](setup.md#the-writer-of-its-code-changes)):
the service `code-writer`, in the same namespace behind the same wall (the public internet,
never the house), as its own account (`hbp-code-writer`), with your key in a settings volume
of its own (0600, its alone; the gateway, SearXNG and everything else never mount it). It
answers the Spark's code relay alone: the Spark's address, one port more (**47481**, which the
namespace's firewall opens to that address only, `deploy/compose.code-writer.yaml`), the same
TLS 1.3 handshake with the same pairing key. Its log keeps when, what kind, refused or not,
the tokens and the stop reason; never what was asked or answered, never the key. On the
Spark, the code relay (`code-relay`, on its own account) sits on the web relay's internal
network and reaches it through the door's port for it, and only by night.

**What it logs**: its audit log (`/var/lib/hbp-web/web.jsonl`) keeps when, which operation,
who asked (`spark-life`, `spark-admin`), refused or not and its code, how many results or
characters came back, and how many details were stripped; **never a query, an address, a
host, a refusal's reason or a page's hash**. Its container log says when it started, which
addresses it refused a connection from, and a failure's kind (never its message, which may
carry an address). SearXNG's container keeps no log at all (`logging: none`: an engine's
error names the address it asked, the search in it). The look-ups themselves are in the
Spark's record, sealed, and in the relay's audit log on the Spark, as before. What is left
outside the house is what always was (the public address, the pages read, the searches as
SearXNG passes them on), and whatever your router or ISP logs of DNS.

**If the gateway PC is down**, or does not let the Spark in, a look-up is a refusal with its
reason ("its computer's connection is down: the gateway PC (gpupc:47480) did not answer"),
which the being reads on its screen and the record keeps, like any other.

## The gateway's rules

| | |
|---|---|
| Who may ask | the life's account (`hbp-life`) and the owner's, read from the socket (`SO_PEERCRED`); anyone else is refused before a byte is read. On the gateway PC: the Spark's address alone, then its pre-shared key (anyone else's connection closed before a byte is read) |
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
| Audit | its own log (`/var/lib/hbp-web/web.jsonl`), which the being's code cannot write: each look-up, who asked, what left the house, refused and why, how much came back and its SHA-256; never the page's text. On the gateway PC (`audit_detail = "minimal"`): when, what kind, who, refused and its code, how much; never what |

A refusal is not an error: it comes back as a result with its reason ("192.168.1.1 is a
private address: the home network: it reads the public web only", "it is a PDF: the
computer reads web pages as text only"), the being reads it, and the record keeps it.

## Privacy: what leaves the house

Before a search or an address leaves the house, the gateway strips from it
(`world/web_privacy.py`; with the gateway on another PC, the Spark's web relay does, before
it leaves the Spark, and the gateway PC once more with the names it has):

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

## Setting it up

**In containers** (the way: [setup.md](setup.md)), on the gateway PC (the 32 GB GPU PC) and
the Spark:

```bash
./hbp setup spark --gateway gpupc          # on the Spark (setup asks, if you leave it out)
./hbp pair gateway                         # on the Spark: prints a join code (the key, and this Spark's address)
./hbp setup gpu gateway --join <CODE>      # on the gateway PC (world gateway on the world PC; gateway alone)
./hbp fetch && ./hbp up                    # on both (the gateway PC pulls SearXNG's image)
./hbp check                                # on both: below
```

On the gateway PC `./hbp up` starts the gateway (`gateway`, account 10003) and the house's
SearXNG (`searxng`, SearXNG's own image, pinned), sharing one network namespace whose
firewall lets them reach the public internet only, and lets the Spark's address alone reach
port 47480 (`web-net`, `deploy/container/fence.py`: the same ranges as the unit's
`IPAddressDeny`); SearXNG listens on a Unix socket in a volume only the gateway mounts, safe
search strict, JSON on (`deploy/searxng/settings.yml`, with a secret key of its own). On the
Spark it starts the web relay. Your names: `~/.config/hbp/web-names.txt` on the Spark; your
blocklist: `web-blocklist.txt` on either (the Spark's refuses before anything leaves it, the
gateway PC's also on the way, through redirects); then `./hbp up`. Ask it yourself, on the
Spark: `./hbp owner python -m world.web_gateway search "how do clouds form"`.

`./hbp check` on the Spark: "web relay" (its account, its internal network, nothing of the
life's or the record's), **"gateway PC: reachable"** and **"gateway PC: authenticated"** (the
relay's own probe: a status over TLS with the key, and a wrong key refused), "life: the
gateway PC" (no way of its own there), and in `system_check.py` "web gateway" (it names the
gateway PC), "web: private", "searxng". On the gateway PC: "gateway's wall", **"searxng"**
(it answers on its socket), **"gateway: the house"** (its rules refuse home addresses, the
Spark's among them), "gateway: the internet", "gateway: its port", **"gateway: who it
answers"** (its firewall lets the Spark's address alone in, and a connection from the gateway
PC itself is dropped), "gateway: what it keeps", "searxng's log". The registry's names reach
the relay through `web-names`, which writes them again whenever the registry changes.

**On one machine** (`./hbp setup all`) the gateway stays beside the life, on its socket, as
before; **on the Spark itself**: `./hbp setup spark gateway` (then the Spark keeps its
internet). A Spark set up before the gateway had a role of its own keeps it on the Spark
until `./hbp setup spark --gateway ADDRESS` moves it. If the Spark's address changes (give it
a fixed one), pair again, or on the gateway PC `./hbp setup gateway --spark-address
ADDRESS` and `./hbp up`.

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

**What was tested here** for the gateway on another PC (`tests/test_web_remote.py`, all on
loopback: the Spark and anyone else are addresses of this machine): the life's own client
through the relay's socket to a gateway answering on TCP with TLS and the key, a search and a
page, the names and email stripped before they left the "Spark", the `web` rows sealed, the
gateway PC's log without a query, an address or a host; another address refused before a byte
was read (no handshake tried), with the right key too; a wrong key or identity refused, a new
key taken without a restart; home addresses, the blocklist, schemes and credentials refused by
the relay before anything left; a gateway PC that does not answer read as a refusal; the
probe `./hbp check` runs; `system_check` through the relay; both halves as processes
(`python -m world.web_gateway serve`). `tests/test_hbp.py`: the role, the settings each
machine gets, the door's upstreams, the join code, the pairing, the checks, the firewall's
rules (checked by `nft` in a namespace of their own) and `./hbp offline`. In Docker
(`tests/test_gateway_containers.py`, `HBP_DOCKER_TESTS=1`; run here with a stand-in image
holding this checkout's code, Python 3.13 and `nft`): the namespace's own firewall and the
gateway's listener, with the Spark and another PC of the house as containers on one network:
the Spark answered over TLS with the key and a wrong key refused, the other PC dropped by the
firewall (its counter grew) with the right key, the namespace unable to reach either, the
names stripped, the log without the query. Not tested here: Docker's published port reached
from another machine (rehearsal.md's checklist).

**What was tested here** for the gateway itself (`tests/test_computer.py`, no real internet: every server a fake on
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
