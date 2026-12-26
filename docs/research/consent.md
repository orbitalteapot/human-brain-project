# Taking part: what is recorded, and your rights

Version 2, December 2026. Read this before your first visit. The owner records which
version you read and what you agreed to (`python -m brain.research.participants add`).

## What this is

This is a research project. A developmental artificial brain lives with a body in a
simulated house. It learns from what happens to it, by day and at night. You visit it in
that world, through an avatar, to see how it reacts to you. Afterwards the researchers
analyse the record of what happened.

The other people in the house (Marit, Tobias, Ingrid, Nora) are small AI models playing a
role. They are not people.

## What is recorded

Tick what you agree to on the last page. Anything you do not tick is not recorded about
you, or you cannot take part in that way.

- **Your words.** Everything you say to it or near it, typed or spoken, is kept word for
  word in its memory and in the research record. It is not summarised: if you say a phone
  number, the number is kept. Please do not tell it anything you do not want kept.
(The owner has decided that anyone who consents, researcher or guest, may have their
voice and face enrolled so that it recognises them. Without that consent you take part
with your words and movement only.)

- **Your voice.** This applies only if you speak through a microphone. Your voice is used
  to recognise you. It is turned into a *voice signature*, a few dozen numbers about pitch
  and timbre, and a *voice print*, 512 numbers from a speaker-recognition model. Both are
  kept. They are **biometric data**: they can identify you. The sound recording itself is
  not kept in its memory, unless you tick the voice clips below.
- **Your face and how you look.** If a camera sees you, views of your face are kept as
  numbers so that it can recognise you, together with how your avatar looks in the world.
  Face views are **biometric data**.
- **Short clips of your voice, if you tick it (new in version 2).** A few seconds of the sound
  of your voice each time, at most eight clips (about half a minute in all, the newest kept),
  from your enrolment and your visits. Without them, when the entity's speaker-recognition
  model is upgraded it no longer knows your voice until you speak to it again; with them, your
  voice print is made again from them. The clips are the sound itself: **biometric data**, and
  more than the numbers above. You may agree to voice prints without agreeing to clips.
- **Small pictures of your face, if you tick it (new in version 2).** Only when a robot's camera
  sees you more sharply than the entity's everyday view (which is kept as video anyway): a small
  crop of your face, at most sixteen, so your face views can be made again when its eyes are
  upgraded. **Biometric data**. You may agree to face views without agreeing to these.
- **Your movement and actions in the world.** Where your avatar goes, what you do, and
  what you give it or show it.
- **Around you.** The record also keeps what it says and does, its inner state while you
  are there, when each session starts and ends, and the researchers' markers and notes.
  Those notes may describe you.

What you tell it about yourself ("my sister is called Ingrid") is kept as something you
said about yourself. It will remember you from one visit to the next. That is the point.
It may also mention you, or what you said, to other researchers and to the household.

## Where it is kept

On the owner's own machines at home, on the home network, except while the entity is away
on a training trip (below). Apart from those trips nothing is uploaded or sent to the
internet, and no cloud service is used. The household's models also run on the owner's own
devices.

The entity has a computer of its own in the house, and while it sits at it, it may look
things up on the internet (search, and read pages), during research sessions too. Before
anything it looks up leaves the house, the names of everyone taking part (yours
included), email addresses and phone numbers are taken out. Every look-up is kept in the
record (what it searched for or opened, whether anything was taken out), so researchers
can see what it looked up, and when; a research protocol may switch its computer's
connection off for a session.

## Who sees it

- The **owner** sees everything.
- The **researchers** in this project see the record and the analyses, **including your
  real name**: the owner has decided that every enrolled researcher may see the identified
  record. Exports and reports replace names with pseudonyms by default. You will be
  **R01**, **G01** or similar, and that pseudonym is never given to anyone else. Your
  words stay word for word in exports; only your name is replaced.
- The **entity** remembers you, and may talk about you.
- Nobody outside the project sees it unless you agree separately.

## How long

For as long as the project runs and the owner keeps the entity living, unless you
withdraw. **Retention, as the owner decided:** your words, voice prints and face views are
kept for the life of the project, so that how the entity develops can be studied across
years. You can withdraw and be forgotten at any time (below); nothing is kept past the
end of the project.

## Your rights

- You may **stop a session** at any time, for any reason.
- You may **ask what is kept about you.** The owner can show you how much of you is in
  each store (`participants show <pseudonym> --holdings`).
- You may **withdraw** at any time, without giving a reason, and **be forgotten**.

### What being forgotten does

When you withdraw, the owner stops the entity and runs the forgetting
(`participants withdraw`). It removes your words, your name, your voice prints and
voice signatures, your face views, your voice clips and face crops, how your avatar looks, and what you told it about
yourself. These are removed from every store the entity keeps (its long memory, its
people memory, its diary, its conversations, its episodic memory) and from the research
record. Where something else quoted you or named you, for example the entity saying
"hello" with your name, your part is replaced by "[forgotten]". Your pseudonym is kept and
marked withdrawn, so the record still shows that someone withdrew. It is never reused.
The owner gets a report, with numbers only, of what was removed from each store.

**One thing about your name is kept: a salted fingerprint of it.** It is there so that
nobody can take part under your name after you withdrew, you included, without consenting
again: a session or a visit under that name is turned away, saying that the person of that
name withdrew. The fingerprint is a one-way digest of your name, made with a random value
kept on the owner's machine. It cannot be turned back into your name, and nothing beside it
says who you were, your pseudonym or when you withdrew. Two limits: someone who can read
the participants registry and guesses your name can check the guess; and if you are the
only person who ever withdrew, the single withdrawn entry makes it plain that the
fingerprint is yours. If you want to take part again, you consent again. You are registered
anew with a new pseudonym, never your old one, and the fingerprint is removed.

### What being forgotten cannot do

Please read this part carefully. These limits are real.

- **What it has already learned from you stays.** Each night the entity learns from its
  day: the numbers that make up its brain (its *weights*) change a little. Whatever it
  learned from you is mixed into those numbers along with everything else, and it
  **cannot be picked out and removed**. Forgetting removes your words, name, voice
  prints and face views from every store and record. It does not remove what learning
  has already absorbed. The only way to undo that would be to return the entity to a
  version from before it met you. That would also erase everything it has learned since,
  from everyone. **The owner has decided this is never done:** its life only moves
  forward.
- **That a session happened stays.** The time, the entity's own reactions and inner
  state, and measurements such as how far away a voice was all stay, without your name
  or words.
- **Some short words cannot be traced to you.** Something short you said that others
  also say ("yes", "hello there") is removed where you said it, but not where someone
  else said the same. Words the world did not attribute to you cannot be found as yours.
- **Finished analyses stay; raw exports go.** Analyses already finished or published
  from pseudonymised data, before you withdrew, may stay as they are: they carry your
  pseudonym, never your name. Raw exports and researchers' notes that carry your
  pseudonym or name must be deleted. Backups are outside the stores the forgetting
  reaches.
- **It takes a pause.** Forgetting runs while the entity is stopped, so it happens at
  the next pause the owner makes, not mid-conversation.

## What you may say about what you are, and what it is (the owner fills this in)

The entity may ask you sincerely what you are, or what it is. The owner decides how it
learns the nature of its world. The current rule for the household is this: if the
entity sincerely asks what they are, they do not claim to be human and do not reveal that
they are models. They say **"That's a question for the owner."** (`docs/people.md`).

**For researchers and guests, the owner's rule is the same as the household's:** if it
sincerely asks what you are, or what it is, do not claim to be human, do not say what you
are or what it is, and answer **"That's a question for the owner."** Every session runs
under this one rule, so no protocol differs from another in what the entity is told.
Note in the session (a marker or a note) whenever it asks.

## Its welfare

The record watches the entity's inner state (`docs/research/governance.md`). If it
shows sustained pain or distress, the session **ends** (reason `welfare`), any protocol
in progress **stops**, the researchers are alerted (the research page and the visit
client), and **no new research session starts until after its next night**. Other
signs, such as falling health or high disturbance, raise an alert only. When the owner or
the alert says stop, you stop.

## Training trips: away from the house for a while

Now and then the owner may send the entity away from the house for a while, typically a few
days, to train on a computer rented from a company, with more graphics cards than the house
has (a *training trip*: `./hbp trip`, `docs/trips.md`). Everything it is goes with it: its
brain, all of its memories and the research record. It comes home when the trip ends.

- **No research session takes place while it is away.** The record says where it went, when
  and why, and when it came back.
- **The rented computer is not the owner's.** What goes there is encrypted on its way over
  the internet, but it is **not encrypted while it is stored there**: whoever runs that
  computer could, in principle, read it. When the entity comes home, the copy there is
  deleted, and the record says so.
- **By agreeing to this text you agree that your data may go too:** your words (in its memory
  and in the record) and, if you agreed they may be recorded, your voice prints and face views,
  and your voice clips and face crops if you ticked them.
- **People who have not agreed** (a stranger it met, a guest who is not registered) keep their
  voice prints, face views and any clips or crops at home on a trip, unless the owner decides
  otherwise; the record
  then says so, never by name. Their words go with it all the same: they run through its memory
  and the record, and cannot be left behind.
- Withdrawing works as always. A withdrawal asked for while it is away is carried out once it
  is home again.

## If this text changes

The version of this text is on its first line, and the owner records which version you agreed
to. If the text changes, you are asked to read the new version and agree again before your
next session; until you do, nothing more about you is recorded. Your pseudonym, and what you
agreed may be recorded, stay as they were unless you change them.

**What changed in version 2:** only the two new boxes, voice clips and face crops, which you
tick apart. Everything version 1 says holds unchanged in version 2. As version 1 promised, if you
agreed to it you are asked to read this version and agree again before your next session; what
was kept under version 1 stays as it was, and no clip or crop of you is ever kept unless you
tick them here.

## Your agreement

| | |
|---|---|
| Your name (as the world will know you) | |
| Role (researcher or guest) | |
| May be recorded: words | yes / no |
| May be recorded: voice (voice signature and voice print) | yes / no |
| May be recorded: face (face views) | yes / no |
| May be recorded: movement and actions in the world | yes / no |
| May be kept: short clips of your voice (new in version 2) | yes / no |
| May be kept: small crops of your face from a robot's camera (new in version 2) | yes / no |
| Date | |
| Consent text version | 2 |
| Pseudonym given (filled in by the owner) | |
| Your signature | |
| The owner's signature | |
