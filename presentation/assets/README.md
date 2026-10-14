# Media assets

Drop screenshots, recordings and PDFs here, then point the matching slot at them in `index.html`.
Each placeholder carries a lime **Slot N** chip.

## Slot map

| Slot | Where | Status |
|---|---|---|
| 1 | §02 tab **01 / Familiar** | ✅ `v1-familiar.mp4` — 764×894, 49s |
| 2 | §02 tab **02 / Unseen** | ✅ `v1-unseen.mp4` — 786×948, 1m45s |
| 3 | §02 tab **↗ / Read V1 paper** | ✅ `v1-paper.pdf` — 9 pages |
| 4 | §10 Where we are | ⬜ Video — pipeline running end to end |
| 5 | §10 Where we are | ⬜ Screenshot — training curves |
| 6 | §10 Where we are | ⬜ Screenshot — generalization results matrix |
| 7 | §09 Machines — CUDA | ✅ `machine-rog.jpg` — 1280×670 |
| 8 | §09 Machines — M4 | ✅ `machine-m4.jpg` — 528×378 |
| 9 | §09 Machines — Cloud | ✅ `machine-cloud.png` — 366×278 |

All three supplied images sit on pure black, so the machine boxes are black too: the
photo background merges with the box and only the hardware appears, floating. They are
CSS backgrounds (`background-size: contain`) at 0.6 opacity — 0.22 + greyscale for Cloud —
drifting on a 9s loop, offset 3s apart, with the label pinned above them on its own layer.
A bottom scrim keeps the label readable over the bright ROG screen.

To swap any of them later, just replace the file with the same name.

Both recordings are portrait, so tabs 01 and 02 use a split layout: video pinned at its
natural aspect on the left, commentary filling the space on the right. If you swap in a
landscape recording later, drop the `split` class from that `.panel-body` and it goes
full width.

## Filling a slot

**Video** — replace the whole `<figure>` block:

```html
<figure class="media panel-media">
  <video src="assets/v1-familiar.mp4" controls muted loop playsinline></video>
</figure>
```

Videos are `object-fit: contain` inside a fixed-height panel, so any aspect ratio
scales down to fit rather than resizing the block. Use `controls` for a recording you
want to talk over; add `autoplay` only if it should start on tab switch.

**PDF** — the paper tab already has the markup commented out; swap the `<figure>` for:

```html
<iframe class="panel-pdf" src="assets/v1-paper.pdf#view=FitH" title="V1 paper"></iframe>
```

It scrolls inside the panel without leaving the section.

**Screenshot**:

```html
<figure class="media">
  <img src="assets/results-matrix.png" alt="Generalization results">
</figure>
```

## Notes

- Keep images ≥1600px wide — the page renders up to 1280px and gets projected.
- The §02 panel is pinned at 610px for every tab, so nothing shifts when switching.
  If a recording looks too small, tell me and I'll raise `--panel-h` in `css/story.css`.
- `deck.html` is the earlier 17-slide version, kept as a fallback (`css/deck.css` + `js/deck.js`).

## Institute logo (top panel)

The nav bar shows the RNS logo in its right corner. Save the logo as:

    presentation/assets/rns-logo.png

It renders at 44px tall (34px on small screens), width auto. Until the file exists the
`<img>` hides itself via `onerror`, so the nav looks clean rather than showing a broken
icon. A transparent-background PNG works best against the white nav.
