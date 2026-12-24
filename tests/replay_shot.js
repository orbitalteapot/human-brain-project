// Plays a browser session replay in headless Chromium: errors, requests that left the file,
// whether the bodies move when it plays, subtitles, seeking and stepping; and screenshots.
// Usage: node tests/replay_shot.js <replay.html> <screenshot.png>
// Prints one JSON line. A second screenshot (<name>-dark.png) is taken in the dark theme.
const { chromium } = require("playwright");
const path = require("path");

(async () => {
  const [file, shot] = process.argv.slice(2);
  const browser = await chromium.launch();
  const out = {};
  for (const scheme of ["light", "dark"]) {
    const page = await browser.newPage({ viewport: { width: 1360, height: 1000 }, colorScheme: scheme });
    const errors = [], requests = [];
    page.on("pageerror", e => errors.push(String(e)));
    page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
    page.on("request", r => { if (!r.url().startsWith("file:")) requests.push(r.url()); });
    await page.goto("file://" + path.resolve(file));
    await page.waitForLoadState("load");
    const where = () => page.evaluate(() => [...document.querySelectorAll("#bodies ellipse")]
      .map(e => e.getAttribute("cx") + "," + e.getAttribute("cy")).join(" "));
    const before = await where();
    await page.evaluate(() => window.replay.seek(1.0));
    await page.click("#b-play");
    await page.waitForTimeout(1500);
    await page.click("#b-play");
    const after = await where();
    // seek to the first line it heard from a person, so a subtitle shows
    const firstHeard = await page.evaluate(() => {
      const w = window.replay.data.words.find(w => w.kind === "heard");
      return w ? w.t : null;
    });
    if (firstHeard !== null) await page.evaluate(t => window.replay.seek(t + 0.5), firstHeard);
    const subtitle = await page.evaluate(() => document.getElementById("subs").textContent);
    // the timeline: click at two thirds
    const timeline = await page.$("#timeline");
    await timeline.scrollIntoViewIfNeeded();
    const box = await timeline.boundingBox();
    await page.mouse.click(box.x + box.width * (52 + 940 * 0.66) / 1000, box.y + box.height * 0.5);
    const timeAfterSeek = await page.evaluate(() => window.replay.time);
    await page.keyboard.press("ArrowRight");
    const stepped = await page.evaluate(t => window.replay.time - t, timeAfterSeek);
    // a moment with words on screen for the picture
    if (firstHeard !== null) await page.evaluate(t => window.replay.seek(t + 0.5), firstHeard);
    await page.evaluate(() => window.scrollTo(0, 0));
    const bodies = await page.evaluate(() => [...document.querySelectorAll("#bodies > g")].filter(g => g.style.display !== "none").length);
    const wide = await page.evaluate(() => [...document.querySelectorAll("section.card, .side .card")]
      .filter(e => e.scrollWidth > e.clientWidth + 1).map(e => (e.querySelector("h2, h3") || e).textContent.slice(0, 40)));
    const target = scheme === "light" ? shot : shot.replace(/\.png$/, "-dark.png");
    if (target) await page.screenshot({ path: target, fullPage: true });
    if (scheme === "light") Object.assign(out, { moved: before !== after, subtitle, timeAfterSeek, stepped, bodies,
      frames: await page.evaluate(() => window.replay.frames), wide });
    out.errors = (out.errors || []).concat(errors);
    out.requests = (out.requests || []).concat(requests);
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
