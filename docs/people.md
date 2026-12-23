# The people of the house

The people the being lives with are **small AI models, each playing a role**. They are not
scripted characters. Each person:
- perceives the world the way the being does, egocentrically, through the same contract
  (`world/api.py`), so they know only what they have seen or been told;
- decides what to say and what to do within their role;
- has a memory of their own.

The world walks them where they decide to go and handles the physics.

## The owner's decisions

- **They are small models with a role to play.** Each person runs on one small model
  (about 1–4B parameters) on the owner's phones and small PCs, via llama.cpp or Ollama.
  Everything stays on the home network.
- **What they say about what they are: the owner decides.** If the being sincerely asks
  a person what they are, they do not claim to be human and do not reveal that they are
  models. They deflect to the owner ("that's a question for the owner"). The owner
  chooses when and how the being learns the nature of its world. Outside such questions
  they stay in character.
- **A housemate.** Besides Mara, Teo and Ilse, a fourth person lives in the house: at
  home in the evenings and asleep there at night, so the being is rarely alone for
  long. The owner can edit the role card.

## What stays fixed

- **Measurement stays valid.** During the self-awareness scenarios (false belief,
  unexpected contents, the mirror mark test, the look-alike), people switch to the
  scripted behaviour in `world/scenarios.py`, so results never depend on a model
  improvising.
- **One household, defined once.** Both worlds read the same role cards and routines,
  so a change to the household never makes them drift apart.
- **The being cannot change them.** `world/` is protected from its own code changes
  (`docs/self-change.md`). Only the owner edits the people.
- **No internet.** A person's model endpoint must be on the home network;
  `system_check.py` marks anything else red.
