# Research: the pages, in reading order

Researchers visit the entity in its simulated house to see how it reacts, and analyse a
tamper-evident record of what happened afterwards. These pages cover that, from the rules
everyone follows to the reference for each tool.

## For a researcher

Read the first two before your first visit. The rest when you need them.

| Page | What it is |
|---|---|
| [handbook.md](handbook.md) | **Start here.** The house rules, then every task with its commands: consent, tokens, visiting, protocols, preregistration, blind coding, analysis, ethics in practice. |
| [consent.md](consent.md) | The consent text you read and sign (version 1): what is recorded, who sees it, how long it is kept, withdrawing and what forgetting cannot undo. |
| [visiting.md](visiting.md) | The visit client in research mode: join tokens, sessions, markers, notes, the observer panel, blind mode, keys and errors. |
| [household.md](household.md) | The household during an experiment (`normal`, `quiet`, `elsewhere`, `away`) and how the entity decides whom it answers. |
| [protocols.md](protocols.md) | Protocols: writing one, its steps, running it on a fork or live, the measures, the daily battery, forks. |
| [rigour.md](rigour.md) | Preregistration, blind coding and inter-rater reliability, the study report, with the mirror mark study worked through. |
| [analysis.md](analysis.md) | Loading the record, the tables, derived measures, comparisons, exports, reports and the research page. |
| replay.md | **Pending:** watching a session again, in a browser or in 3D. It is being merged from other work and is not in this branch yet. |

## Reference

| Page | What it is |
|---|---|
| [governance.md](governance.md) | The participants registry, forgetting a person store by store, the welfare rules, and the owner's decisions. |
| [capture.md](capture.md) | What the living entity writes into the record, row kind by row kind; the research API; what `learn: false` keeps from its nights; the record's writer process. |
| [../lesions.md](../lesions.md) | The lesion study: each part of its brain silenced in turn, one probe per job, the dissociation matrix; whether the self-awareness measures see the parts they should. The `lesions` battery runs it on a fork. |
| [contract.md](contract.md) | What every part shares: the record, the registry, the API's shape, the welfare pause, learning from a session. |

## For the owner

| Page | What it is |
|---|---|
| [../operations.md](../operations.md) | Daily and weekly checks, failures, enrolling and withdrawing people, updating the code, backups, the robot day. |
| [../setup.md](../setup.md) | Setting up every machine as containers (`./hbp`): the life, its record's writer, the pages, the world, the hosts, the anchors. |
| [../setup-without-containers.md](../setup-without-containers.md) | The alternative: a venv, systemd units, the life and the record's writer under accounts of their own. |
| [../rehearsal.md](../rehearsal.md) | Every guide followed end to end on one machine: what failed, what was fixed, what only the real machines can show, and a checklist for them. |
| [../security-review.md](../security-review.md) | The services and the research data, finding by finding. |
| [../people.md](../people.md) | The people of the house and the rule about what they are. |

## The owner's decisions, in one place

| Question | Decision | Where it is enforced or written |
|---|---|---|
| What a visitor says if it sincerely asks what they are, or what it is | "That's a question for the owner." | [consent.md](consent.md), [../people.md](../people.md) |
| What it is told about who a researcher is | Nothing | [governance.md](governance.md), decision 2 |
| Where it lives, and in what language | Norway (Oslo unless the owner sets another place); the household is Norwegian and speaks English with it, and it learns where it lives from what it is told | [../people.md](../people.md), "Their days in Norway" |
| How long people's data is kept | The life of the project; anyone may withdraw and be forgotten at any time | [consent.md](consent.md) |
| Whose voice and face may be enrolled | Anyone who consents | [governance.md](governance.md), decision 6 |
| Who sees the identified record | Every enrolled researcher; exports and reports are pseudonymised by default | [analysis.md](analysis.md), [governance.md](governance.md), decision 7 |
| A withdrawal and others' exports | Finished pseudonymised analyses may stay; raw exports and notes are deleted | [consent.md](consent.md) |
| Going back to a checkpoint from before someone came | Never | [governance.md](governance.md), decision 5 |
| Training it for a while on a rented machine outside the house | Allowed: the whole life goes, unencrypted at rest there, and its copy there is deleted when it returns; research pauses while it is away. The consent text says so; the voice prints and face views of anyone who never consented (a stranger, a guest who is not registered) stay home unless the owner decides otherwise, and their words go | [consent.md](consent.md), [../trips.md](../trips.md) |
| Sustained pain or distress in a session | The session ends, a protocol stops, researchers are alerted, no session until after its next night | [governance.md](governance.md), "What a firing does" |
| Learning from sessions | By default; a session may ask not to be | [contract.md](contract.md), section 4 |
| Protocols that perturb it | On a copy, by default | [protocols.md](protocols.md) |
| It may refuse what anyone asks | Always | [handbook.md](handbook.md), section 2 |
