// Drives the owner's page's remote with Playwright: put a film on, see its subtitle, pause.
// Usage: node tests/world_tv.js <base url> [screenshot.png]
// Prints one JSON line: what the page showed and its player's source.
const { chromium } = require("playwright");

(async () => {
  const [base, shot] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  // The visitor's join token (world/join_tokens.py), as the page keeps it: in the tab, never in the address.
  if (process.env.WORLD_JOIN_TOKEN) await page.addInitScript(t => sessionStorage.setItem("join-token", t), process.env.WORLD_JOIN_TOKEN);
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  await page.goto(`${base}/?name=Owner`);
  await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("joined"), null, { timeout: 15000 });
  await page.waitForFunction(() => document.querySelectorAll("#films option").length > 0, null, { timeout: 15000 });
  await page.click("#tv-play");
  await page.waitForFunction(() => document.getElementById("tv-status").textContent.includes("River"), null, { timeout: 15000 });
  await page.waitForFunction(() => document.getElementById("subtitle").textContent.length > 0, null, { timeout: 20000 });
  const subtitle = await page.textContent("#subtitle");
  const source = await page.evaluate(() => document.getElementById("film").getAttribute("src"));
  await page.click("#tv-toggle");
  await page.waitForFunction(() => document.getElementById("tv-status").textContent.includes("paused"), null, { timeout: 15000 });
  if (shot) await page.screenshot({ path: shot });
  const status = await page.textContent("#tv-status");
  console.log(JSON.stringify({ subtitle, source, status, errors }));
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
