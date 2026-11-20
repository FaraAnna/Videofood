# Dapur Warisan — video animasi makanan Melayu (16:9)

Animasi laman web "Dapur Warisan" atas laptop: Nasi Lemak → Satay → Roti Canai → Kuih Lapis → hidangan penuh.

- Sumber animasi: `src/index.html` (fungsi `render(t)`; tukar teks dalam `SCENES`)
- Render semula: `node scripts/render.js output/dapur-warisan.mp4` (perlu Playwright + ffmpeg)
- Output: `output/dapur-warisan.mp4` — 1920×1080, 30fps, ~23s, tanpa audio
