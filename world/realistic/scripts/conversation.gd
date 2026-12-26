# How the people of the house take turns talking with the being, and when they stop: the
# reference world's world/conversation.py, with the same rules and the same numbers
# (tests/people_talk.json holds the test vectors both worlds are checked against, so the two
# cannot drift apart).
#
# The soak (docs/soak.md, finding A) found the household answering every line the being said,
# all day. A person here talks like a person instead. Each person has one of these
# (Conversation.new(seed), people.gd), and it decides, for each line said to them, whether
# they take a turn. Whatever then speaks the turn (the template, the person's own model through
# minds.gd, or a model hosting them through the person-runner) speaks only the turns given here:
#
# * One answer a turn. Lines said to them while their answer is still to come (on their lips,
#   or their model still thinking) are part of the same turn: heard, not answered again. A
#   turn is open for at most TURN_SECONDS if the answer never comes.
# * Not every line. A question, a greeting, goodbye, thanks, their own name, a gesture or a
#   touch is answered while the conversation lasts; any other remark after the first is
#   answered about REMARK_CHANCE of the time (they listen to the rest).
# * Conversations end. After ANSWERS answers (drawn per conversation) they close it with a
#   line of their own and go back to what they were doing. For REST_SECONDS after (drawn),
#   they start nothing with that body again and answer only a question that names them, or a
#   touch. A conversation nobody speaks in for LAPSE_SECONDS is over by itself.
# * A bound. At most PER_MINUTE lines a minute of world time in answer to anyone (closing
#   lines and gestures answered included). A hosted model's own unasked lines count too.
#
# Everything is in world time and on each person's own random stream. The admin "ask" (the
# measures' and the scenarios' questions) is not a conversation and is not paced.
extends RefCounted

const C = preload("res://scripts/consts.gd")

## How many answers a conversation has before they close it (inclusive range, drawn).
const ANSWERS := [4, 6]
## How long after closing a conversation they start nothing with that body (seconds, drawn).
const REST_SECONDS := [120.0, 300.0]
## A conversation in which nobody has spoken for this long is over (seconds).
const LAPSE_SECONDS := 20.0
## The longest a turn stays open waiting for its answer to be said (seconds).
const TURN_SECONDS := 15.0
## The most lines a person says in answer to anyone in one minute of world time.
const PER_MINUTE := 6
## How often a plain remark (no question, greeting or name) after the first is answered.
const REMARK_CHANCE := 0.6
## What they say to close a conversation.
const CLOSINGS := ["Anyway, I'd better get on.", "Right, I'll get on now.", "Let's talk again later.",
	"Well, back to what I was doing."]

const QUESTION_START := "(?i)^\\s*(?:\\w+\\s*,\\s*)?(?:what|where|who|whose|when|why|how|which|is|are|am|do|does|did|can|could|will|would|shall|should)\\b"
const SOCIAL := "(?i)\\b(?:hello|hi|hey|hiya|good (?:morning|afternoon|evening|night)|bye|goodbye|goodnight|thank|thanks|sorry|please)\\b"

static var _question_re: RegEx = null
static var _social_re: RegEx = null


## Whether a line is a question.
##
## A line ending in "?", or beginning with a question word (after a name and a comma: "Anna,
## where is it").
static func asks(text) -> bool:
	if _question_re == null:
		_question_re = RegEx.create_from_string(QUESTION_START)
	var line := str(text if text != null else "").strip_edges()
	return line.ends_with("?") or _question_re.search(line) != null


## A line people answer whenever they are talking at all: a question, a greeting, goodbye,
## thanks, sorry, please.
static func wants_answer(text) -> bool:
	if _social_re == null:
		_social_re = RegEx.create_from_string(SOCIAL)
	return asks(text) or _social_re.search(str(text if text != null else "")) != null


## A span of world time in ticks, rounded.
static func ticks(seconds: float) -> int:
	return int(round(seconds / C.TICK_SECONDS))


# One person's conversations (Conversation.new(seed)), and the turns they take in them. rng
# is theirs: a RandomNumberGenerator, or anything with randi_range (a conversation's length),
# randf (a remark answered or not), randf_range (a rest) and randi (a closing line).
var rng
var open: Dictionary = {}          # partner -> {partner, started, last, answers, limit}
var resting: Dictionary = {}       # partner -> the tick their rest ends
var pending: Dictionary = {}       # partner -> the tick a turn's answer is due by
var spoken: Array = []             # ticks of their answers in the last minute
var counts := {"answered": 0, "closed": 0, "same_turn": 0, "listened": 0, "resting": 0,
	"over_minute": 0, "lapsed": 0}


func _init(seed_value: int = 0) -> void:
	var r := RandomNumberGenerator.new()
	r.seed = seed_value
	rng = r


# ------------------------------------------------------------------ the clock --
## Brings the bookkeeping up to ``tick``: answers more than a minute old leave the minute's
## count, conversations nobody has spoken in for LAPSE_SECONDS lapse, turns whose answer is
## overdue close, and rests that have run out end. Every other method calls it first, so the
## state is always the state at the tick asked about.
func _tidy(tick: int) -> void:
	var minute: int = ticks(60.0)
	while not spoken.is_empty() and tick - int(spoken[0]) >= minute:
		spoken.pop_front()
	var lapse: int = ticks(LAPSE_SECONDS)
	for partner in open.keys():
		if tick - int(open[partner]["last"]) > lapse:
			open.erase(partner)
			counts["lapsed"] += 1
	for partner in pending.keys():
		if tick > int(pending[partner]):
			pending.erase(partner)
	for partner in resting.keys():
		if tick >= int(resting[partner]):
			resting.erase(partner)


## How many more answers they may give in this minute of world time.
func budget_left(tick: int) -> int:
	_tidy(tick)
	return maxi(PER_MINUTE - spoken.size(), 0)


# ---------------------------------------------------------------------- turns --
## Someone (``partner``, a body's id) said ``text`` to them, or made a gesture at them
## (``kind`` "gesture") or touched them ("touch"): whether they take a turn, by the rules at
## the top of this file. Returns "answer" (take the turn: answer it), "close" (take the
## turn: close the conversation) or null (heard, not answered). ``named``: the line says
## their name. ``grace_seconds``: how long the answer may take before the turn closes
## without it.
func turn(tick: int, partner: String, text: String = "", named: bool = false, kind: String = "line",
		grace_seconds: float = TURN_SECONDS):
	_tidy(tick)
	var conversation = open.get(partner, null)
	if conversation != null:
		conversation["last"] = tick
	if pending.has(partner):
		counts["same_turn"] += 1
		return null                                # their answer is still to come
	var is_resting := resting.has(partner)
	var urgent: bool = kind == "touch" or (named and asks(text))
	if is_resting and not urgent:
		counts["resting"] += 1
		return null
	if spoken.size() >= PER_MINUTE:
		counts["over_minute"] += 1
		return null
	if is_resting:                                 # answered, but no new conversation begins
		return _take(tick, partner, "answer", grace_seconds)
	if conversation == null:
		conversation = _new(partner, tick)
		open[partner] = conversation
	if int(conversation["answers"]) >= int(conversation["limit"]):
		close(tick, partner)
		return _take(tick, partner, "close", grace_seconds)
	var must: bool = kind == "gesture" or kind == "touch" or named or wants_answer(text)
	if not must and int(conversation["answers"]) > 0 and float(rng.randf()) >= REMARK_CHANCE:
		counts["listened"] += 1
		return null
	conversation["answers"] = int(conversation["answers"]) + 1
	return _take(tick, partner, "answer", grace_seconds)


func _new(partner: String, tick: int) -> Dictionary:
	return {"partner": partner, "started": tick, "last": tick, "answers": 0,
		"limit": int(rng.randi_range(int(ANSWERS[0]), int(ANSWERS[1])))}


func _take(tick: int, partner: String, what: String, grace_seconds: float) -> String:
	spoken.append(tick)
	pending[partner] = tick + maxi(1, ticks(grace_seconds))
	counts["answered" if what == "answer" else "closed"] += 1
	return what


## Their answer to partner was said: the turn is over.
func said(partner: String) -> void:
	pending.erase(partner)


## They began a conversation themselves (a greeting): it counts as an answer.
func opened(tick: int, partner: String) -> void:
	_tidy(tick)
	var conversation = open.get(partner, null)
	if conversation == null:
		conversation = _new(partner, tick)
		open[partner] = conversation
	conversation["last"] = tick
	conversation["answers"] = int(conversation["answers"]) + 1


## The conversation with partner is over; they rest from it for a while.
func close(tick: int, partner: String) -> void:
	open.erase(partner)
	resting[partner] = tick + ticks(float(rng.randf_range(float(REST_SECONDS[0]), float(REST_SECONDS[1]))))


## A closing line, drawn from CLOSINGS on their own random stream.
func closing() -> String:
	return CLOSINGS[int(rng.randi()) % CLOSINGS.size()]


## Whether a conversation with partner is going on now.
func talking_with(tick: int, partner: String) -> bool:
	_tidy(tick)
	return open.has(partner)


# ----------------------------------------------------------- their own lines --
## Whether a line of their own (a hosted model's unasked words) fits this minute.
func may_say(tick: int) -> bool:
	return budget_left(tick) > 0


## A line of their own was said: it counts toward this minute's bound.
func spoke(tick: int) -> void:
	_tidy(tick)
	spoken.append(tick)


## What the conversations are now (for the runner, a test).
func state(tick: int) -> Dictionary:
	_tidy(tick)
	var out_open := {}
	for p in open:
		out_open[p] = {"answers": open[p]["answers"], "limit": open[p]["limit"], "since": open[p]["started"]}
	var waiting: Array = pending.keys()
	waiting.sort()
	return {"open": out_open, "resting": resting.duplicate(), "pending": waiting,
		"this_minute": spoken.size(), "counts": counts.duplicate()}
