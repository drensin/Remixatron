/**
 * @fileoverview Lightweight background timer Web Worker for the Web Audio
 * lookahead scheduler.
 *
 * Browsers throttle main-thread `setInterval` to >= 1000 ms when a tab is in
 * the background, which can starve beat-boundary scheduling. Dedicated Web
 * Workers are exempted from aggressive tab throttling, so this worker emits
 * steady ticks back to `RemixAudioPlayer`.
 */

/** @type {?number} */
let timerId = null;

self.onmessage = (event) => {
  const data = event && event.data ? event.data : {};
  if (data.type === 'start') {
    if (timerId !== null) {
      clearInterval(timerId);
    }
    const intervalMs = Math.max(
        10, Math.min(500, Math.floor(Number(data.intervalMs) || 50)));
    timerId = setInterval(() => {
      self.postMessage({type: 'tick'});
    }, intervalMs);
  } else if (data.type === 'stop') {
    if (timerId !== null) {
      clearInterval(timerId);
      timerId = null;
    }
  }
};
