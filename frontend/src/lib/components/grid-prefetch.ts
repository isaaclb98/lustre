/**
 * The grid's pre-fetch trigger, as pure logic.
 *
 * The trigger decides when to fetch the next page of photos. It is
 * the same decision for every layout, but only the SELF-LAID-OUT
 * layouts (justified, masonry) need the arithmetic below — the uniform
 * grid has a virtualizer that tells it which rows are on screen.
 *
 * WHY THE ARITHMETIC IS IN VIEWPORT SPACE
 * ---------------------------------------
 * `remaining` is how much of the laid-out grid is still BELOW the fold.
 *
 * `rectTop` is the grid wrapper's top in VIEWPORT coordinates and
 * `layoutHeight` is the grid's own height, so `rectTop + layoutHeight`
 * is the grid's bottom in viewport coordinates. The viewport's own
 * bottom is `innerHeight` in that same space — and the scroll terms
 * cancel, because the grid's document offset (rectTop + scrollY) and
 * the viewport's (scrollY + innerHeight) both carry the same scrollY.
 *
 * Comparing against `scrollY + innerHeight` instead would mix the two
 * spaces: that understates the remaining gap by exactly the scroll
 * distance, so the further down the page the user is, the sooner the
 * next page is fetched. Measured at the bottom of a page: 3282px of
 * gap reported against 5976px of actual gap — thirteen viewports of
 * content left while the grid thought there were two.
 */

/** How many viewports ahead of the end the next page is fetched. */
export const PRE_FETCH_AHEAD = 2;

/**
 * How much of the laid-out grid is still below the fold, in pixels.
 *
 * Negative means the grid's bottom is already above the viewport's
 * bottom — the user has reached the end.
 */
export function remainingBelowFold(
  rectTop: number,
  layoutHeight: number,
  innerHeight: number
): number {
  return rectTop + layoutHeight - innerHeight;
}

/**
 * Whether the next page should be fetched.
 *
 * The threshold is PRE_FETCH_AHEAD viewports: the page is fetched
 * while that much content is still below the fold, so the user never
 * reaches the end with nothing loading.
 */
export function shouldPrefetch(
  remaining: number,
  innerHeight: number,
  prefetchAhead: number = PRE_FETCH_AHEAD
): boolean {
  return remaining < prefetchAhead * innerHeight;
}
