// Renders a research report in headless Chromium: errors, overlapping chart text, a screenshot.
// Usage: node tests/research_report_shot.js <report.html> <screenshot.png> [light|dark]
// Prints one JSON line: page errors, failed requests, figure count, overlapping SVG labels,
// whether a chart's tooltip appeared on hover, and whether any request left the file.
const { chromium } = require("playwright");
const path = require("path");

(async () => {
  const [file, shot, scheme] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1200, height: 900 }, colorScheme: scheme || "light" });
  const errors = [], requests = [];
  page.on("pageerror", e => errors.push(String(e)));
  page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
  page.on("request", r => { if (!r.url().startsWith("file:")) requests.push(r.url()); });
  await page.goto("file://" + path.resolve(file));
  await page.waitForLoadState("load");
  const report = await page.evaluate(() => {
    const overlaps = [];
    for (const svg of document.querySelectorAll("svg.plot")) {
      const boxes = [...svg.querySelectorAll("text")].map(t => ({ text: t.textContent, r: t.getBoundingClientRect() }))
        .filter(b => b.r.width > 0 && b.text.trim());
      for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i].r, b = boxes[j].r;
        const w = Math.min(a.right, b.right) - Math.max(a.left, b.left);
        const h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
        if (w > 1 && h > 1) overlaps.push([boxes[i].text, boxes[j].text]);
      }
    }
    const wide = [...document.querySelectorAll("section.card, figure")].filter(e => e.scrollWidth > e.clientWidth + 1)
      .map(e => (e.querySelector("h2, .title") || e).textContent.slice(0, 60));
    return { figures: document.querySelectorAll("figure.chart").length, overlaps, wide,
             title: document.title, h1: (document.querySelector("h1") || {}).textContent };
  });
  // hover the first line chart: the crosshair's tooltip must appear
  let tooltip = null;
  const chart = await page.$("figure.line svg");
  if (chart) {
    await chart.scrollIntoViewIfNeeded();
    const box = await chart.boundingBox();
    await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5);
    await page.waitForTimeout(100);
    tooltip = await page.evaluate(() => { const t = document.querySelector(".tip"); return t && !t.hidden ? t.textContent : null; });
    await page.mouse.move(0, 0);
  }
  await page.evaluate(() => window.scrollTo(0, 0));
  if (shot) await page.screenshot({ path: shot, fullPage: true });
  console.log(JSON.stringify({ ...report, errors, requests, tooltip }));
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
