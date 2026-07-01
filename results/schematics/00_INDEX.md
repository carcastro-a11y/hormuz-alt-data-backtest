# Schematics — How to Use This Folder

This folder contains ASCII layout briefs for every model and every research process in
the project. They're designed to be fed into a diagram generator (GPT's image tool,
Claude artifacts, Mermaid live editor, Excalidraw, etc) as a layout specification, not
rendered literally as ASCII art.

## Files in this folder

- **`01_PROCESS_SCHEMATICS.md`** — 6 schematics covering the research arc:
    1. The overall V0 → V3 → Final research journey
    2. The V3 logic-guided search loop in detail
    3. The pre-registered nested model comparison
    4. The sign-inversion diagnostic (why v2 failed)
    5. The refiner relabeling pass
    6. Why maritime tilt failed (M3 vs M4)

- **`02_MODEL_SCHEMATICS.md`** — 8 schematics covering each model:
    - M0 SPY benchmark
    - M1 naive labels
    - M2 oil_beta weighted
    - M3 + Brent momentum (winner)
    - M4 + maritime tilt (H1 failure)
    - M5 v2 depletion-clock (anti-pattern)
    - M6 iter 17 (genuine survivor)
    - M7 iter 39 (overfit champion)
    - Plus a comparative summary table

## How to feed these to GPT's image generator

### Option A: Direct paste with prompt wrapper

Paste any schematic block into GPT with this prompt structure:

```
Render the following ASCII layout as a clean architecture diagram.
Use rounded rectangles for boxes, arrows for flows, and a professional
academic/finance presentation style. Use a muted color palette
(navy, slate gray, single accent color). Keep all labels exactly as
shown. Make boxes flow vertically for processes and horizontally
for comparisons.

[paste the ASCII block here]
```

### Option B: Verbal description with selective use of structure

If GPT renders the ASCII too literally, instead describe the structure verbally:

```
Create an architecture diagram for a financial strategy backtesting pipeline
with the following components arranged top-to-bottom:

1. Top: a row of three metadata boxes (ticker, role, oil_beta)
2. Middle: a single decision box ("if oil_beta > +0.3 then long, ...")
3. Below: a "daily rebalance + apply costs" processing box
4. Bottom: "strategy returns" output

Use rounded rectangles, downward arrows between boxes, and a finance-deck
visual style (navy boxes, white text). Include parameter labels on the side.
Title: "M2 — Oil-Beta Weighted Long-Short"
```

### Option C: Mermaid syntax for easy editing

If you want editable diagrams, ask GPT to convert each ASCII schematic to
Mermaid syntax. Then paste into mermaid.live for instant SVG export. Example
prompt:

```
Convert this ASCII layout to Mermaid flowchart syntax. Use TD (top-down)
direction. Preserve all labels exactly. Use square brackets for processing
boxes, parens for input/output, and diamonds for decisions.

[paste ASCII]
```

## Recommended visualizations to actually build

If you only have time to render a few:

1. **The 3-panel comparison plot** (already in `13_final_consolidated_plot.png`) is
   your hero visual. It needs no rebuilding.

2. **Schematic 1 (overall research arc)** from `01_PROCESS_SCHEMATICS.md` — this is
   the "story of the project" diagram. Render it as a 4-stage horizontal flow.

3. **Schematic 3 (nested model comparison)** from `01_PROCESS_SCHEMATICS.md` — this
   anchors the methodology. Render as a pipeline with the 6 models in a sub-row.

4. **Model M3 schematic** from `02_MODEL_SCHEMATICS.md` — this is your "winning
   architecture" diagram. Render with clean boxes and the parameter callouts.

5. **M7 (overfit) vs M6 (survivor) side-by-side** — this is the methodological lesson.
   Render two panels side by side with the test/fwd Sharpe pulled out as big numbers.

## A note on style consistency

For a deck or paper, keep a single visual style across all diagrams. Suggested:

- Color: navy boxes with white text for "model architectures"; slate gray for "process
  steps"; one accent color (e.g. teal) for "key findings" or callouts
- Typography: sans-serif for diagrams, serif for body text
- Arrows: thin gray, with text labels where the flow has conditions
- All boxes the same width, all arrows the same weight
- Title above each diagram in a slightly heavier weight than body labels

## A note on what each writeup is good for

Each writeup paragraph is sized for slide notes or a paper's figure caption (~100-150
words). They are NOT sized for body prose — they're too dense. For body prose, expand
each writeup into 3-4 paragraphs covering: (1) what the model/process does, (2) what
problem it solves or what hypothesis it tests, (3) what we found, (4) what we learned
and what we'd do differently next time.
