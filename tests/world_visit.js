// Drives the owner's page with Playwright: open it as a visitor, walk, talk.
// Usage: node tests/world_visit.js <base url> <name> <text> [screenshot.png]
// Prints one JSON line: where the avatar started and ended, and what the page logged.
const { chromium } = require("playwright");

(async () => {
  const [base, name, text, shot] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 760 }, deviceScaleFactor: shot ? 2 : 1 });
  // The visitor's join token (world/join_tokens.py), as the page keeps it: in the tab, never in the address.
  if (process.env.WORLD_JOIN_TOKEN) await page.addInitScript(t => sessionStorage.setItem("join-token", t), process.env.WORLD_JOIN_TOKEN);
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  await page.goto(`${base}/?name=${encodeURIComponent(name)}`);
  await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("joined"), null, { timeout: 15000 });
  const where = () => page.evaluate(async () => {
    const s = await (await fetch("/api/state")).json();
    const me = s.agents.find(a => a.kind === "visitor");
    return me ? [me.x, me.y, me.heading] : null;
  });
  const start = await where();
  await page.click("#map");
  await page.keyboard.down("w");
  await page.waitForTimeout(1500);
  await page.keyboard.up("w");
  await page.keyboard.down("ArrowLeft");
  await page.waitForTimeout(400);
  await page.keyboard.up("ArrowLeft");
  const end = await where();
  await page.fill("#say", text);
  await page.press("#say", "Enter");
  await page.waitForFunction(t => document.getElementById("log").textContent.includes(t), text, { timeout: 15000 });
  await page.waitForTimeout(1200);
  if (shot) await page.screenshot({ path: shot });
  const logText = await page.textContent("#log");
  console.log(JSON.stringify({ start, end, log: logText, errors }));
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
