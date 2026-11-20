// Usage: node scripts/render.js [out.mp4] [--preview t1,t2,...]
const { chromium } = require('playwright');
const { spawn } = require('child_process');
const path = require('path');
(async () => {
  const args = process.argv.slice(2);
  const pi = args.indexOf('--preview');
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  page.on('pageerror', e => console.error('PAGE ERROR', e.message));
  await page.goto('file://' + path.resolve(__dirname, '../src/index.html'));
  await page.evaluate(() => document.fonts.ready);
  if (pi >= 0) {
    const ts = args[pi + 1].split(',').map(Number);
    const dir = args[pi + 2] || '.';
    for (const t of ts) { await page.evaluate(t => render(t), t); await page.screenshot({ path: `${dir}/p_${t}.jpg`, quality: 80, type: 'jpeg' }); }
    await browser.close(); return;
  }
  const out = args[0] || 'output/dapur-warisan.mp4';
  const fps = 30, total = await page.evaluate(() => TOTAL), n = Math.round(total * fps);
  const ff = spawn('ffmpeg', ['-y', '-v', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-i', '-',
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], { stdio: ['pipe', 'inherit', 'inherit'] });
  for (let f = 0; f < n; f++) {
    await page.evaluate(t => render(t), f / fps);
    const buf = await page.screenshot({ type: 'jpeg', quality: 95 });
    if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
    if (f % 60 === 0) console.log(`frame ${f}/${n}`);
  }
  ff.stdin.end();
  await new Promise(r => ff.on('close', r));
  await browser.close();
  console.log('done', out);
})();
