"""Draw docs/where-it-runs.svg: which machine runs what, and what flows between them."""
from xml.sax.saxutils import escape

W, H = 1680, 1150
INK, SUB, CARD, PAGE, EDGE = "#191919", "#666666", "#ffffff", "#f9f9f9", "rgba(11,11,11,0.12)"
ACCENT = {"core": "#2370cd", "self": "#6a4ce2", "motor": "#f47230", "night": "#008a17",
          "borrowed": "#00b894", "world": "#666666"}
out = []


def add(s):
    out.append(s)


def machine(x, y, w, h, name, spec):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="#f1f1f1" stroke="#dcdcdc" stroke-width="1.5"/>')
    add(f'<text x="{x+20}" y="{y+34}" font-size="19" font-weight="700" fill="{INK}">{escape(name)}</text>')
    add(f'<text x="{x+20}" y="{y+56}" font-size="13.5" fill="{SUB}">{escape(spec)}</text>')


def card(x, y, w, h, title, lines, group):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{CARD}" stroke="{EDGE}"/>')
    add(f'<rect x="{x}" y="{y+12}" width="5" height="{h-24}" rx="2.5" fill="{ACCENT[group]}"/>')
    add(f'<text x="{x+18}" y="{y+27}" font-size="14.5" font-weight="650" fill="{INK}">{escape(title)}</text>')
    for i, line in enumerate(lines):
        add(f'<text x="{x+18}" y="{y+48+i*17}" font-size="12.5" fill="{SUB}">{escape(line)}</text>')


def arrow(points, both=False):
    d = "M" + " L".join(f"{px},{py}" for px, py in points)
    start = ' marker-start="url(#head)"' if both else ""
    add(f'<path d="{d}" fill="none" stroke="{SUB}" stroke-width="1.8"{start} marker-end="url(#head)"/>')


def label(x, y, text, anchor="middle", weight="400"):
    add(f'<text x="{x}" y="{y}" font-size="12.5" font-weight="{weight}" fill="{SUB}" text-anchor="{anchor}">{escape(text)}</text>')


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
    f'font-family="system-ui, -apple-system, Segoe UI, sans-serif">')
add('<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#666666"/></marker></defs>')
add(f'<rect width="{W}" height="{H}" fill="{PAGE}"/>')
add(f'<text x="40" y="54" font-size="28" font-weight="700" fill="{INK}">Where everything runs</text>')
add(f'<text x="40" y="82" font-size="15" fill="{SUB}">Only what it learns runs on the Spark. The world, '
    f'its frozen senses and every borrowed model run on the other machines.</text>')

# ------------------------------------------------------------------ machines
machine(40, 120, 280, 250, "You", "laptop, PC or VR headset")
card(60, 196, 240, 150, "Visiting the world",
     ["your avatar in the house", "walk with WASD and the mouse", "talk by typing or by voice",
      "see its needs and what it holds"], "world")

machine(400, 120, 880, 360, "World PC", "RTX GPU, 32 GB · Godot 4 · realistic house and garden")
card(420, 196, 270, 128, "The realistic world",
     ["house, garden, day and night", "physics, doors, food, a fire", "a mirror; marks it can feel"], "world")
card(705, 196, 270, 128, "Its body",
     ["walks, looks, grabs, eats, sleeps", "needs: energy, rest, warmth,", "pain, health"], "world")
card(990, 196, 270, 128, "The people",
     ["Marit, Tobias and Ingrid", "daily routines, their own beliefs", "they talk to it and to you"], "world")
card(420, 338, 400, 120, "Its eyes and ears",
     ["a 224-pixel camera in its head, 5 times a second",
      "what it hears, by distance, through walls"], "world")
card(840, 338, 420, 120, "Frozen senses (borrowed)",
     ["DINOv2-B turns its view into features (~0.2 GB)",
      "Whisper's encoder does the same for sound (~1.3 GB)",
      "never trained; never on the Spark"], "borrowed")

machine(400, 600, 880, 500, "DGX Spark", "128 GB unified memory · ~4.0B trained parameters · ~69 GB in training (estimated)")
card(420, 676, 270, 150, "The self",
     ["feelings: progress, surprise", "confidence in its own answers",
      "'something is off' (introspection)", "agency and its body schema"], "self")
card(705, 676, 270, 150, "Core",
     ["workspace: 24 layers, 16 from", "Qwen3.5-2B, reading its regions",
      "memory, prediction, drives,", "curiosity, connections it forms"], "core")
card(990, 676, 270, 150, "Language",
     ["reading and speech, inherited", "from Qwen3.5-2B, then its own",
      "think: inner speech before acting", ""], "core")
card(420, 840, 270, 120, "Motor cortex",
     ["chooses each moment: walk,", "look, grab, eat, sleep, speak"], "motor")
card(705, 840, 270, 120, "Sense layers it trains",
     ["object slots over the features", "hearing above Whisper's frames"], "core")
card(990, 840, 270, 120, "Choosing",
     ["attend, ask, consult, think,", "use a tool, read, replay, report"], "motor")
card(420, 974, 555, 108, "Every night, 01:00–05:00",
     ["consolidate what it was told · practise checkable questions",
      "form new connections · tune or grow its core · kept only if nothing was forgotten"], "night")
card(990, 974, 270, 108, "The guard",
     ["changes to its own code are", "tested sealed off, reversible"], "self")

machine(1360, 600, 280, 250, "Teacher PC", "GPU, 16 GB · optional")
card(1380, 676, 240, 150, "Qwen3.5-9B, 4-bit (~6 GB)",
     ["teaches language: the likely", "next words for what it reads",
      "writes reasoning at night", "for practice questions"], "borrowed")

machine(1360, 120, 280, 250, "Phones and small PCs", "llama.cpp or Ollama · optional")
card(1380, 196, 240, 150, "Small language models",
     ["the people's minds, so they", "can hold a real conversation",
      "advisors it can consult", "(it learns which help)"], "borrowed")

# ------------------------------------------------------------------ flows
arrow([(320, 290), (400, 290)], both=True)
label(360, 272, "you walk", weight="600")
label(360, 316, "and talk", weight="600")
arrow([(1360, 270), (1280, 270)])
label(1320, 252, "people's", weight="600")
label(1320, 296, "words", weight="600")
# world <-> Spark
arrow([(520, 480), (520, 600)])
label(532, 530, "what it senses, 5 times a second", anchor="start", weight="600")
label(532, 547, "seen things, voices, sounds, its body", anchor="start")
arrow([(800, 600), (800, 480)])
label(812, 570, "what it does", anchor="start", weight="600")
label(812, 587, "walk, grab, eat, speak", anchor="start")
arrow([(1100, 480), (1100, 600)])
label(1112, 530, "its view and sounds", anchor="start", weight="600")
label(1112, 547, "as features", anchor="start")
# teacher -> Spark
arrow([(1360, 760), (1280, 760)])
label(1320, 742, "teaches", weight="600")
label(1320, 786, "language", weight="600")
# phones <-> Spark (advice), routed in the gap between the World PC and the Spark
arrow([(1500, 370), (1500, 556), (1240, 556), (1240, 600)], both=True)
label(1488, 540, "advice when it chooses to consult", anchor="end", weight="600")

# ------------------------------------------------------------------ legend
legend = [("core", "trained on the Spark"), ("self", "the self"), ("motor", "choosing and acting"),
          ("night", "night"), ("borrowed", "borrowed or frozen models"), ("world", "the world and you")]
lx = 40
for group, text in legend:
    add(f'<rect x="{lx}" y="1116" width="14" height="14" rx="3" fill="{ACCENT[group]}"/>')
    add(f'<text x="{lx+22}" y="1128" font-size="13" fill="{SUB}">{escape(text)}</text>')
    lx += 30 + 7.2 * len(text) + 28
add(f'<text x="{W-40}" y="1128" font-size="12.5" fill="{SUB}" text-anchor="end">'
    f'Links between your machines: wired 1 GbE recommended; phones on Wi-Fi.</text>')

add("</svg>")

if __name__ == "__main__":
    from pathlib import Path

    here = Path(__file__).resolve().parent
    (here / "where-it-runs.svg").write_text("\n".join(out), encoding="utf-8")
    print(here / "where-it-runs.svg")
