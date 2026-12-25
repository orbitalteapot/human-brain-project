// The capabilities film's pages, drawn by a browser (scripts/make_video.py runs this with
// Node and Playwright; Chrome or Chromium, wherever it is installed):
//
//   node scripts/video_pages.cjs picture IN.svg|URL OUT.png WIDTH [SCALE] [light|dark]
//       a page or picture, its whole height, WIDTH css pixels wide (SCALE: device pixels each)
//   node scripts/video_pages.cjs mind URL TOKEN_FILE OUTDIR SECONDS [QUESTION]
//       a screen recording of the live /mind page (OUTDIR/*.webm, 1280x720) with its owner's
//       page token: the brain's regions, then a line said to it on the page, the policy
//       weighing what to do and choosing; OUTDIR/mind.json says when each part began.
//
// The browser: $CHROME, else Playwright's own, else /usr/bin/google-chrome or chromium.
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

function browserPath() {
  if (process.env.CHROME) return process.env.CHROME;
  for (const p of ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser']) {
    if (fs.existsSync(p)) return p;
  }
  return undefined;                      // Playwright's own browser, if it has one
}

async function launch() {
  return chromium.launch({ executablePath: browserPath(), args: ['--no-sandbox', '--disable-gpu', '--disable-component-update', '--disable-background-networking'] });
}

async function picture([source, out, width, scale, scheme]) {
  const browser = await launch();
  const context = await browser.newContext({ viewport: { width: Number(width), height: 600 },
    deviceScaleFactor: Number(scale || 1), colorScheme: scheme || 'light' });
  const page = await context.newPage();
  if (source.endsWith('.svg')) {
    // An SVG on its own, inline in a page: drawn at the width asked, its height as its viewBox says.
    const svg = fs.readFileSync(source, 'utf8').replace(/^<\?xml[^>]*>/, '');
    await page.setContent(`<!DOCTYPE html><html><head><style>html,body{margin:0;background:transparent}
      svg{display:block;width:${Number(width)}px;height:auto}</style></head><body>${svg}</body></html>`);
  } else {
    const url = /^[a-z]+:\/\//.test(source) ? source : 'file://' + path.resolve(source);
    await page.goto(url, { waitUntil: 'load' });
  }
  await page.waitForTimeout(800);
  await page.screenshot({ path: out, fullPage: true });
  await browser.close();
}

async function mind([url, tokenFile, outdir, seconds, question]) {
  const token = fs.readFileSync(tokenFile, 'utf8').trim();
  fs.mkdirSync(outdir, { recursive: true });
  const browser = await launch();
  const context = await browser.newContext({ viewport: { width: 1280, height: 720 }, colorScheme: 'light',
    recordVideo: { dir: outdir, size: { width: 1280, height: 720 } } });
  // The owner's page token, where the page keeps it (it asks for it otherwise).
  await context.addInitScript((t) => { sessionStorage.setItem('hbp-page-token', t); }, token);
  const began = Date.now();
  const at = {};
  const mark = (what) => { at[what] = (Date.now() - began) / 1000; };
  const page = await context.newPage();
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForSelector('#h-brain');
  await page.waitForTimeout(1500);
  mark('brain');
  const total = Number(seconds) * 1000;
  await page.waitForTimeout(total * 0.25);
  // Down to what it is deciding, and say something to it on the page.
  const scrollTo = async (selector, ms) => {
    const y = await page.evaluate((s) => document.querySelector(s).getBoundingClientRect().top + window.scrollY - 16, selector);
    await page.evaluate(([top, ms]) => {
      const from = window.scrollY, t0 = performance.now();
      const step = (now) => {
        const u = Math.min(1, (now - t0) / ms), e = u * u * (3 - 2 * u);
        window.scrollTo(0, from + (top - from) * e);
        if (u < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }, [y, ms]);
    await page.waitForTimeout(ms + 200);
  };
  mark('scroll');
  await scrollTo('#h-choose', 1800);
  mark('deciding');
  const box = page.locator('#text');
  await box.click();
  await box.pressSequentially(question || 'what is the capital of norway?', { delay: 70 });
  await page.waitForTimeout(400);
  await box.press('Enter');
  mark('asked');
  // Its turn: the policy weighs its eight actions and chooses; the answer comes in its own words.
  await page.waitForTimeout(total * 0.4);
  mark('back');
  await scrollTo('#h-brain', 1800);
  await page.waitForTimeout(total * 0.15);
  mark('end');
  const video = page.video();
  await context.close();
  const file = video ? await video.path() : null;
  fs.writeFileSync(path.join(outdir, 'mind.json'), JSON.stringify({ video: file, at }, null, 1));
  await browser.close();
}

const [mode, ...rest] = process.argv.slice(2);
const run = { picture, mind }[mode];
if (!run) {
  console.error('usage: video_pages.cjs picture|mind ...');
  process.exit(2);
}
run(rest).catch((e) => { console.error(e); process.exit(1); });
