"""Draw docs/how-it-works.svg: the brain and how it works."""
from xml.sax.saxutils import escape

W, H = 1680, 1120
INK, SUB, LINE, CARD, PAGE = "#191919", "#666666", "#c2c2c2", "#ffffff", "#f9f9f9"
ACCENT = {"exp": "#666666", "sense": "#257de0", "core": "#2370cd", "self": "#6a4ce2",
          "choose": "#f47230", "instr": "#00b894", "learn": "#008a17"}
out = []
def add(s): out.append(s)

def box(x, y, w, h, title, lines, group, size=15):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{CARD}" stroke="rgba(11,11,11,0.12)"/>')
    add(f'<rect x="{x}" y="{y+12}" width="5" height="{h-24}" rx="2.5" fill="{ACCENT[group]}"/>')
    add(f'<text x="{x+18}" y="{y+28}" font-size="{size}" font-weight="650" fill="{INK}">{escape(title)}</text>')
    for i, line in enumerate(lines):
        add(f'<text x="{x+18}" y="{y+50+i*18}" font-size="12.5" fill="{SUB}">{escape(line)}</text>')

def arrow(points, label=None, dashed=False, lx=None, ly=None, anchor="middle", both=False):
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    start = ' marker-start="url(#head)"' if both else ""
    add(f'<path d="{d}" fill="none" stroke="{SUB}" stroke-width="1.6"{dash}{start} marker-end="url(#head)"/>')
    if label:
        add(f'<text x="{lx}" y="{ly}" font-size="12" fill="{SUB}" text-anchor="{anchor}">{escape(label)}</text>')

def band(x, y, w, h, title, right=False):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="none" stroke="#e7e7e7" stroke-width="1.5"/>')
    tx, anchor = (x + w - 16, "end") if right else (x + 16, "start")
    add(f'<text x="{tx}" y="{y+24}" font-size="13" font-weight="650" fill="{SUB}" letter-spacing="0.06em" text-anchor="{anchor}">{escape(title.upper())}</text>')

add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">')
add('<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#666666"/></marker></defs>')
add(f'<rect width="{W}" height="{H}" fill="{PAGE}"/>')
add(f'<text x="40" y="54" font-size="28" font-weight="700" fill="{INK}">How the brain works</text>')
add(f'<text x="40" y="82" font-size="15" fill="{SUB}">It sees and hears a life, borrows language from a teacher, and a measured self decides what to do — including which borrowed model to ask.</text>')

# ---- bands
band(24, 108, 250, 620, "Experience")
band(290, 108, 250, 620, "Senses")
band(556, 108, 770, 620, "Thinking and remembering")
band(1342, 108, 314, 620, "The self, deciding")
band(24, 748, 1632, 350, "Instruments, learning and devices", right=True)

# ---- experience
box(40, 150, 218, 150, "A life, 0–30 years", ["video and audio, 16 h a day", "175,320 hours", "with its transcripts", "(yours; transcoded to 128p)"], "exp")
box(40, 320, 218, 120, "Books and speech", ["fetched automatically:", "Gutenberg, LibriSpeech", "and modern text"], "exp")
box(40, 460, 218, 140, "You, talking to it", ["typed, or camera and mic", "through talk.py, chat.py,", "live.py or the web page"], "exp")

# ---- senses
box(306, 150, 218, 120, "Vision", ["object slots: who and what", "is there, and where"], "sense")
box(306, 290, 218, 120, "Hearing", ["speech to characters,", "and the sound of the room"], "sense")
box(306, 430, 218, 140, "Reading", ["text in the teacher's", "vocabulary, trimmed to", "what the corpus uses"], "sense")

# ---- thinking
box(572, 300, 200, 150, "Thalamus", ["relays the senses,", "gated by the self's", "state and drives"], "core")
box(800, 140, 250, 120, "Prediction (cerebellum)", ["guesses the next moment;", "its error is surprise"], "core")
box(800, 300, 250, 150, "Workspace (prefrontal)", ["one attention over every", "sense, memory and five", "tokens of the self's state"], "core", size=15)
box(800, 490, 250, 140, "Memory (hippocampus)", ["episodes cut at surprise;", "recalls the closest ones;", "a narrative of events"], "core")
box(1076, 140, 234, 120, "Association", ["binds words to the objects", "they name (in training)"], "core")
box(1076, 300, 234, 150, "Drives (hypothalamus)", ["curiosity, boredom and", "sleep pressure; what it", "expects to learn"], "core")
box(1076, 490, 234, 140, "Speaking (Broca)", ["its own words, from the", "workspace — weak, but", "its own"], "core")

# ---- self & choosing
box(1358, 150, 282, 250, "The self (measured)", [
    "interoception: 16 channels",
    "valence = progress against",
    "    what it expected",
    "arousal = surprise against",
    "    its own history",
    "confidence in its own answers",
    "what its actions change",
    "goal = its weakest skill"], "self")
box(1358, 420, 282, 210, "Choosing (basal ganglia)", [
    "attend · ask · consult",
    "use a tool · read · replay",
    "report",
    "learned from what each",
    "choice did to its confidence",
    "and to its goal"], "choose")

# ---- instruments & learning
box(40, 790, 300, 150, "Teacher (frozen open model)", ["distils language into it", "from the first step;", "on the Spark or a 32 GB PC"], "instr")
box(360, 790, 300, 150, "Voice", ["words what the self decided", "to say — its draft, what it", "learned — and adds nothing"], "instr")
box(680, 790, 300, 150, "Consultants and aux brains", ["small models on phones and", "PCs; the self learns which", "one is worth asking"], "instr")
box(1000, 790, 300, 150, "Tools", ["it writes them; you approve;", "they run sandboxed, no", "network unless you grant it"], "instr")
box(1320, 790, 320, 150, "Learning, three ways", ["training: a pass over the life", "conversation: told memories", "sleep: consolidates, and undoes", "itself if it forgot"], "learn")
box(40, 960, 1600, 118, "Devices you enroll", [
    "DGX Spark trains the brain · a 32 GB PC hosts the teacher (text steps ~1.8× faster) · PCs transcode the archive and host aux brains · phones host small aux brains while charging",
    "Each device joins only with your code and its own key; connections are encrypted; the being cannot enroll or reach devices itself."], "learn", size=15)

# ---- arrows: experience -> senses
arrow([(258, 225), (306, 210)]); arrow([(258, 380), (306, 350)]); arrow([(258, 380), (306, 490)])
arrow([(258, 530), (306, 510)])
# senses -> thalamus
for y in (210, 350, 500):
    arrow([(524, y), (572, 375)])
arrow([(772, 375), (800, 375)])
# workspace <-> memory; workspace -> prediction, association, drives, speaking
arrow([(925, 450), (925, 490)]); arrow([(900, 490), (900, 450)])
arrow([(925, 300), (925, 260)])
arrow([(1050, 340), (1076, 220)]); arrow([(1050, 375), (1076, 375)]); arrow([(1050, 420), (1076, 540)])
# prediction's error is surprise, and it goes to the self — routed above the boxes
arrow([(960, 140), (960, 117), (1600, 117), (1600, 150)], "surprise", lx=1200, ly=111)
# the workspace and the self read each other: state in, five self tokens back
arrow([(1050, 330), (1063, 330), (1063, 280), (1358, 280)], "state, both ways", lx=1210, ly=274, both=True)
# drives feed the self
arrow([(1310, 380), (1358, 350)])
# the self sets what the choosing weighs
arrow([(1499, 400), (1499, 420)])
# choosing picks up instruments — each lane under the boxes, labelled once
arrow([(1400, 630), (1400, 652), (510, 652), (510, 790)], "report or ask: the voice words it", lx=760, ly=646)
arrow([(1440, 630), (1440, 672), (830, 672), (830, 790)], "consult", lx=980, ly=666)
arrow([(1480, 630), (1480, 692), (1150, 692), (1150, 790)], "use a tool", lx=1300, ly=686)
# the teacher shapes language during training, from the first step
arrow([(320, 790), (320, 745), (415, 745), (415, 570)], "teacher shapes language, from day one", dashed=True, lx=312, ly=741, anchor="end")
add('</svg>')
open("/home/user/human-brain-project/docs/how-it-works.svg", "w").write("\n".join(out))
print("written")
