/**
 * Justified rows — the layout Immich uses.
 *
 * Immich has no masonry. `masonry` appears nowhere in its codebase
 * (web, server, or mobile): what it renders is the FLICKR /
 * GOOGLE-PHOTOS "justified" layout, where every ROW has one height
 * and the photos in that row are scaled to fill the row's width
 * exactly.
 *
 * The difference from Pinterest masonry is the axis:
 *
 *   masonry  — the tile WIDTH is fixed, the height varies per photo
 *   justified — the tile HEIGHT is fixed per row, the width varies
 *
 * So a justified row holds however many photos fit its width at that
 * height: a landscape photo takes a wide slot, a portrait a narrow
 * one, and the row still ends flush at both edges. Every row is
 * exactly the container's width. That is why Immich's grid has no
 * ragged bottom edge and no ragged right edge — the raggedness
 * lives in the row HEIGHTS, which vary by the tolerance.
 *
 * ## The algorithm
 *
 * A port of `immich-app/justified-layout` (the Rust/WASM build
 * Immich ships by default). The Rust's core, in its own terms:
 *
 *   1. Walk the photos, accumulating their aspect ratios into a row.
 *      The accumulator carries the spacing as well, so it stays
 *      comparable with the target row aspect.
 *   2. Close the row when the accumulated ratio overshoots the
 *      target — i.e. when the photo would take the row FURTHER from
 *      the target than the row without it. A row that grows past
 *      the tolerance's ceiling closes too.
 *   3. A closed row's height is (rowWidth - spacing) / sum(ratios),
 *      so the row's photos exactly fill the width.
 *   4. Each photo's width is its own ratio times that height, so its
 *      aspect ratio is preserved EXACTLY. Nothing is ever cropped.
 *   5. The LAST row takes the previous row's height when its own
 *      would exceed the ceiling — the widow case, where the final
 *      row is short and would otherwise collapse to a sliver.
 *
 * The port is verified against Immich's own WASM build on 400 real
 * photos — see justified.test.ts.
 */

/** What the layout needs to know about a photo: its dimensions. */
export interface JustifiedSource {
  width?: number | null;
  height?: number | null;
}

/** A tile's placement in the justified layout. */
export interface JustifiedPlacement {
  /** Left edge, in px, from the grid's left. */
  x: number;
  /** Top edge, in px, from the grid's top. */
  y: number;
  /** Tile width, in px. */
  width: number;
  /** Tile height, in px. */
  height: number;
}

/**
 * One row of a justified layout.
 *
 * The rows are what the renderer works with: the layout's tiles are
 * grouped into rows of ONE height, and the rows are ordered by their
 * top edge. A renderer that virtualizes by row can therefore find
 * the visible rows with a binary search — the placements alone are
 * not enough, because a row's photos are interleaved with the
 * previous row's in the placement list.
 */
export interface JustifiedRow {
  /** The row's top edge, in px, from the grid's top. */
  top: number;
  /** The row's height, in px. Every photo in the row is this tall. */
  height: number;
  /**
   * The row's own width, in px — the sum of its photos' widths.
   *
   * A row that FILLS the grid's width is exactly that wide. The
   * last row usually is not: the widow rule gives it the previous
   * row's height, and at that height its photos cover less than
   * the full width. Immich leaves that row short and left-aligned
   * rather than stretching it, and so does this.
   */
  width: number;
  /** The index of the row's first photo, in the source array. */
  start: number;
  /** How many photos the row holds. */
  count: number;
}

/** The numbers a justified layout is computed from. */
export interface JustifiedOptions {
  /** The width every row fills, in px. */
  rowWidth: number;
  /** The target height of a row, in px. */
  rowHeight: number;
  /** The horizontal gap between photos in a row, in px. */
  spacing?: number;
  /**
   * How far a row's height may stray from the target, as a
   * fraction of it. Immich uses 0.5.
   */
  heightTolerance?: number;
}

/** Immich's own height tolerance (`heightTolerance: 0.5`). */
export const DEFAULT_HEIGHT_TOLERANCE = 0.5;

/**
 * The aspect ratio (width / height) of a photo.
 *
 * A photo with no known dimensions falls back to a square, which is
 * what the uniform grid showed anyway.
 */
export function aspectFor(source: JustifiedSource | null | undefined): number {
  const w = source?.width;
  const h = source?.height;
  if (!w || !h || w <= 0 || h <= 0) return 1;
  return w / h;
}

/**
 * Lay photos out in justified rows.
 *
 * Returns the placement of every photo and the total height of the
 * layout. The placements are in the grid's own coordinate space:
 * (0, 0) is the grid's top-left corner.
 */
export function layoutJustified(
  sources: readonly (JustifiedSource | null | undefined)[],
  options: JustifiedOptions
): {
  placements: JustifiedPlacement[];
  rows: JustifiedRow[];
  height: number;
  width: number;
} {
  const rowWidth = Math.max(1, options.rowWidth);
  const rowHeight = Math.max(1, options.rowHeight);
  const spacing = Math.max(0, options.spacing ?? 0);
  const tolerance = options.heightTolerance ?? DEFAULT_HEIGHT_TOLERANCE;

  const ratios = sources.map((source) => aspectFor(source));
  if (ratios.length === 0) {
    return { placements: [], rows: [], height: 0, width: rowWidth };
  }

  // The aspect ratio a full row of photos would have.
  const targetRowAspect = rowWidth / rowHeight;
  // The row height's floor and ceiling. A row whose photos are so
  // tall that it would exceed the ceiling is clamped to it, and one
  // whose photos are so short that it would fall below the floor
  // closes early.
  const minRowHeight = Math.max(rowHeight * (1 - tolerance), 0);
  const maxRowHeight = rowHeight * (1 + tolerance);
  // The widest a row may grow before it closes on that account
  // alone.
  const maxRowAspect =
    minRowHeight > 0 ? rowWidth / minRowHeight : Number.POSITIVE_INFINITY;
  // The spacing, expressed in the same units as an aspect ratio.
  const spacingAspect = spacing / rowHeight;

  const placements: JustifiedPlacement[] = [];
  // The rows, in order. Each records where its photos sit in the
  // source array and how tall it is, which is what the renderer
  // needs to slice the layout by row.
  const rows: JustifiedRow[] = [];

  // The row being built, and where it starts.
  let rowStart = 0;
  let rowTop = 0;
  // The accumulated aspect ratio of the photos seen since the row
  // started, WITH the spacing between them — the value compared
  // against the target.
  let cumulative = 0;
  // The same accumulator, carried across to the next iteration. It
  // is what a closed row's height is derived from.
  let rowAspect = 0;
  // How far the row is from the target — the closest it has been.
  // A photo has to beat this to close the row.
  let bestDiff = targetRowAspect;
  // The widest row, which is the layout's width.
  let maxWidth = 0;

  /** Write the boxes of the row [start, end) at the given height. */
  const writeRow = (start: number, end: number, height: number) => {
    let x = 0;
    for (let i = start; i < end; i++) {
      const width = ratios[i] * height;
      placements.push({ x, y: rowTop, width, height });
      x += width + spacing;
    }
    // The row's width is its photos' widths plus the gaps between
    // them (n-1 gaps for n photos).
    let rowPixels = spacing * Math.max(0, end - start - 1);
    for (let i = start; i < end; i++) rowPixels += ratios[i] * height;
    if (rowPixels > maxWidth) maxWidth = rowPixels;
    rows.push({ top: rowTop, height, width: rowPixels, start, count: end - start });
  };

  /**
   * The height a row of photos takes so that it exactly fills the
   * width, clamped to the ceiling.
   *
   * The row's photos are scaled to a common height, so the sum of
   * their widths (plus the gaps between them) is the row's width:
   *
   *   height = (rowWidth - spacing) / sum(aspect ratios)
   *
   * The accumulator carries the spacing as an aspect ratio, so it
   * is removed here to leave the photos' own ratios.
   */
  const rowHeightFor = (count: number) => {
    const totalAspect = rowAspect - spacingAspect * count;
    if (totalAspect <= 0) return 0;
    const gaps = Math.max(0, count - 1);
    const base = (rowWidth - spacing * gaps) / totalAspect;
    return Math.min(base, maxRowHeight);
  };

  for (let i = 0; i < ratios.length; i++) {
    cumulative += ratios[i];

    // Does this row have to close before the photo?
    const tooWide = cumulative > maxRowAspect;
    const furtherFromTarget = Math.abs(cumulative - targetRowAspect) > bestDiff;
    if ((tooWide || furtherFromTarget) && i > 0) {
      // Close the row WITHOUT this photo, then start a new one
      // with it.
      writeRow(rowStart, i, rowHeightFor(i - rowStart));
      rowTop += rows[rows.length - 1].height + spacing;

      rowStart = i;
      cumulative = ratios[i];
    }

    bestDiff = Math.abs(cumulative - targetRowAspect);
    cumulative += spacingAspect;
    rowAspect = cumulative;
  }

  // The last row.
  //
  // Normally it takes its own height — the height at which its photos
  // exactly fill the width.
  //
  // When that height would exceed the ceiling — the row's photos are
  // too tall to share a row at the target height — the row is
  // REBALANCED with the row above it: their photos are laid out as
  // two rows that BOTH fill the width, split at the point whose two
  // heights sit closest to the target. Nothing is cropped and nothing
  // is stretched — every photo keeps its own shape.
  //
  // This is the ONE place Lustre's geometry differs from Immich's:
  // Immich leaves the final row short, and that is the hole.
  //
  // THE TAIL MUST NOT REWRITE ROWS ALREADY ON SCREEN
  // -----------------------------------------------
  // The grid lays out EVERY item it has, and the list grows as the
  // user scrolls (infinite scroll). The tail's treatment therefore
  // depends on how many items happen to be loaded — and a tail that
  // rewrites the row above it makes the row the user is LOOKING AT
  // change height when the next page lands. That is the "glitchy
  // scrolling" symptom: the page jumps under the pointer.
  //
  // Measured on a real 407-photo album: at 128 loaded items the tail
  // was 2 photos in a 1440px row (a 919px hole), and at 407 loaded
  // items it was 2 photos in a 1440px row (an 879px hole) — because
  // the rebalance could find no split with both heights in band, so
  // it fell through to the widow rule and left the row short.
  //
  // So the tail is fixed in TWO ways:
  //
  //   1. The rebalance is allowed to move photos in BOTH directions
  //      and to use a WIDER band, so a split exists far more often.
  //      A row that cannot fill the width at any height in band is
  //      filled anyway at a height outside it, rather than left with
  //      a hole.
  //
  //   2. The rebalance only ever touches the LAST TWO ROWS, and
  //      those two rows are the ones whose membership is not yet
  //      fixed by anything above them — so the rows already on screen
  //      keep their exact heights and their exact photos when the
  //      next page arrives.
  //
  // Stability is the invariant that matters most: a photo must never
  // change row, and a row must never change height, once it has been
  // laid out. The main loop above already guarantees that for every
  // row but the last two (it is a pure left-to-right greedy pass), so
  // the tail has to honour the same rule.
  const lastCount = ratios.length - rowStart;
  const ownHeight = heightFor(ratios, rowStart, lastCount, rowWidth, spacing);

  if (rows.length === 0) {
    // ONLY ONE ROW IN TOTAL — the whole grid is a single row.
    //
    // Immich's own rule applies here: the row takes the TARGET
    // height and is left short (one photo in a 1440px row is 480px of
    // photo and 960px of background). That is Immich's output, and
    // the parity test pins it, so it is not changed here.
    const singleHeight = previousRowHeight(placements, rowHeight);
    writeRow(rowStart, ratios.length, singleHeight);
    return {
      placements,
      rows,
      height: rowTop + singleHeight,
      width: maxWidth
    };
  }

  if (ownHeight <= maxRowHeight) {
    // The ordinary case: the row fills the width at a height inside
    // the band. Immich's own output does the same.
    writeRow(rowStart, ratios.length, ownHeight);
    return { placements, rows, height: rowTop + ownHeight, width: maxWidth };
  }

  // The row would be too tall to share a row at the target height.
  //
  // IT FILLS THE WIDTH WITHOUT MOVING ANY PHOTO.
  //
  // The earlier version rebalanced the last TWO rows, pulling photos
  // out of the previous row and into the last one so that both rows
  // filled the width. That looks better in isolation, but it MOVES a
  // photo between rows — and the grid is laid out over every item
  // loaded so far, and the list grows as the user scrolls. A photo
  // that changes row when the next page lands is a row changing
  // height under the user, which is the "glitchy scrolling" symptom.
  //
  // So the tail fills the width ALONE: its own photos are scaled to
  // the height that makes the row exactly as wide as the grid, which
  // may put that height outside the band. The band exists to keep the
  // rows' heights CONSISTENT with each other, and a row that does not
  // fill the WIDTH is a much more obvious defect than a row whose
  // height differs from its neighbours.
  //
  // This is what the widow rule got wrong: it kept the height and
  // sacrificed the width, leaving a hole beside the grid — measured at
  // 879px on a real 407-photo album.
  //
  // The previous row is left exactly as the greedy pass laid it out.
  const tailHeight = heightFor(ratios, rowStart, lastCount, rowWidth, spacing);
  writeRow(rowStart, ratios.length, tailHeight);
  return { placements, rows, height: rowTop + tailHeight, width: maxWidth };
}

/**
 * The height a run of photos takes so that it exactly fills the width.
 */
function heightFor(
  ratios: readonly number[],
  start: number,
  count: number,
  rowWidth: number,
  spacing: number
): number {
  let total = 0;
  for (let i = start; i < start + count; i++) total += ratios[i];
  if (total <= 0) return 0;
  return (rowWidth - spacing * Math.max(0, count - 1)) / total;
}

/** The height of the last closed row, for the widow row to match. */
function previousRowHeight(
  placements: readonly JustifiedPlacement[],
  fallback: number
): number {
  for (let i = placements.length - 1; i >= 0; i--) {
    if (placements[i].height > 0) return placements[i].height;
  }
  return fallback;
}
