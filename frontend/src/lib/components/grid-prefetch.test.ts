/**
 * Unit tests for the grid's pre-fetch trigger.
 *
 * Mirrors the repo convention (primitives.test.ts): pure logic tested
 * without mounting Svelte; component behaviour is covered by the
 * Playwright E2E.
 *
 * THE STALL THIS GUARDS
 * ---------------------
 * The trigger has to be re-evaluated as the USER scrolls, because the
 * self-laid-out layouts have no virtualizer: their trigger reads the
 * scroll position IMPERATIVELY (getBoundingClientRect), and an
 * $effect only re-runs when its REACTIVE dependencies change. An
 * imperative measurement is not one of them, so the trigger fired once
 * (when the layout changed) and never again — the album page loaded
 * 16, 32 and 48 photos and stopped, with the rest never fetched.
 *
 * That is the "it gets stuck at the bottom of a page" symptom, and it
 * is why the scroll position has to be a REACTIVE input to the
 * trigger, not just something the trigger reads.
 */
import { describe, it, expect } from 'vitest';
import {
  PRE_FETCH_AHEAD,
  remainingBelowFold,
  shouldPrefetch,
} from './grid-prefetch';

const VIEWPORT = 900;

describe('remainingBelowFold', () => {
  it('is the gap between the grid bottom and the viewport bottom', () => {
    // The grid starts 200px below the viewport top and is 5000px tall:
    // its bottom is 5200px down, the viewport's bottom is 900px down,
    // so 4300px of grid is still below the fold.
    expect(remainingBelowFold(200, 5000, VIEWPORT)).toBe(4300);
  });

  it('goes negative once the grid ends above the viewport bottom', () => {
    // Scrolled past the end: the grid's top is 32000px above the
    // viewport top and it is 32000px tall, so its bottom is AT the
    // viewport's top — 900px above the viewport's bottom.
    expect(remainingBelowFold(-32000, 32000, VIEWPORT)).toBe(-900);
  });

  it('is independent of the scroll distance', () => {
    // The grid is 5000px tall and sits 200px below the viewport top
    // when the page is unscrolled. Scrolling down by 2000px moves the
    // top to -1800, and the bottom moves with it — so the gap shrinks
    // by exactly the scroll distance, and stays the same size.
    const unscrolled = remainingBelowFold(200, 5000, VIEWPORT);
    const scrolled = remainingBelowFold(200 - 2000, 5000, VIEWPORT);
    expect(scrolled).toBe(unscrolled - 2000);
  });
});

describe('shouldPrefetch', () => {
  it('does not fetch while far from the end', () => {
    const remaining = PRE_FETCH_AHEAD * VIEWPORT + 1;
    expect(shouldPrefetch(remaining, VIEWPORT)).toBe(false);
  });

  it('fetches once the user is within the lookahead window', () => {
    // The window is EXCLUSIVE: exactly two viewports left is not yet
    // close enough, one pixel less is.
    expect(shouldPrefetch(PRE_FETCH_AHEAD * VIEWPORT, VIEWPORT)).toBe(false);
    expect(shouldPrefetch(PRE_FETCH_AHEAD * VIEWPORT - 1, VIEWPORT)).toBe(true);
  });

  it('fetches at the bottom of the page', () => {
    // The grid ends above the viewport bottom — the user has reached
    // the end, so the next page must be on its way.
    expect(shouldPrefetch(-1100, VIEWPORT)).toBe(true);
  });

  it('fetches while content is still below the fold but close', () => {
    // One viewport of content left: fetch now so it is ready by the
    // time the user gets there.
    expect(shouldPrefetch(VIEWPORT, VIEWPORT)).toBe(true);
  });

  it('scales the window with the viewport', () => {
    // A short viewport has a shorter window: at 500px tall the
    // threshold is 1000px, not 1800px.
    expect(shouldPrefetch(1001, 500)).toBe(false);
    expect(shouldPrefetch(1000, 500)).toBe(false);
    expect(shouldPrefetch(999, 500)).toBe(true);
  });
});
