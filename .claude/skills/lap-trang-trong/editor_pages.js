// Measure how full each page is in the Google Docs editor (Print layout).
// Pass the whole file as the text of javascript_tool on the open Doc; it returns one row per
// page: [page index from 1, blank % of the body area]. Editor page = PDF page; printed = page - 12.
// Pages are rendered lazily, so it scrolls page by page and reads each page's canvas.
// Fails loudly (tainted canvas, no pages found) so the skill falls back to screenshots.
await (async () => {
  const PX_PER_CM = 96 / 2.54;
  const TOP = Math.round(3.0 * PX_PER_CM);           // top margin, docs/bao-cao/00-index.md §4
  const BOTTOM = Math.round(3.5 * PX_PER_CM);        // bottom margin (footer lives inside it)
  const scroller = document.querySelector('.kix-appview-editor');
  if (!scroller) return 'FAIL: no .kix-appview-editor (not Print layout?)';
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const first = document.querySelector('.kix-page-paginated');
  if (!first) return 'FAIL: no .kix-page-paginated';
  const pageH = first.offsetHeight;
  scroller.scrollTop = 0; await sleep(400);
  const tops = [...document.querySelectorAll('.kix-page-paginated')].map(p => p.offsetTop).sort((a, b) => a - b);
  const step = tops.length > 1 ? tops[1] - tops[0] : pageH + 10;
  const n = Math.round(scroller.scrollHeight / step);
  const rows = [];
  for (let i = 0; i < n; i++) {
    scroller.scrollTop = tops[0] + i * step;
    let page = null;
    for (let t = 0; t < 20 && !page; t++) {   // pages render lazily: wait up to 2 s
      await sleep(100);
      page = [...document.querySelectorAll('.kix-page-paginated')]
        .find(p => Math.abs(p.offsetTop - (tops[0] + i * step)) < step / 2 && p.querySelector('canvas'));
    }
    if (!page) { rows.push([i + 1, null, 'not rendered']); continue; }
    let last = TOP;
    try {
      for (const c of page.querySelectorAll('canvas')) {
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        const sy = c.height / page.offsetHeight;
        const x0 = Math.floor(c.width * 0.12), x1 = Math.floor(c.width * 0.92);
        for (let y = Math.floor((pageH - BOTTOM) * sy) - 1; y >= TOP * sy; y--) {
          let dark = false;
          for (let x = x0; x < x1; x += 2) {
            const k = (y * c.width + x) * 4;
            if (d[k + 3] > 0 && (d[k] + d[k + 1] + d[k + 2]) / 3 < 200) { dark = true; break; }
          }
          if (dark) { last = Math.max(last, y / sy); break; }
        }
      }
    } catch (e) { return 'FAIL: ' + e; }
    // images may be separate <img> elements over the canvas
    for (const im of page.querySelectorAll('img')) {
      const b = im.getBoundingClientRect(), pb = page.getBoundingClientRect();
      const bottom = b.bottom - pb.top;
      if (b.height > 20 && bottom < pageH - BOTTOM) last = Math.max(last, bottom);
    }
    const blank = (pageH - BOTTOM - last) / (pageH - BOTTOM - TOP);
    rows.push([i + 1, Math.round(blank * 100)]);
  }
  scroller.scrollTop = 0;
  return JSON.stringify(rows);
})()
