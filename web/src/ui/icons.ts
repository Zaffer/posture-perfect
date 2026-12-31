// A single, stroke-based icon vocabulary for the studio and its sheets.
const paths = {
  camera: "M3 7h4l2-3h6l2 3h4q1 0 1 2v10q0 1-2 1H4q-2 0-2-2V9q0-2 1-2Z M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  off: "M3 3l18 18M7 7H4q-2 0-2 2v9q0 2 2 2h13M10 4h5l2 3h3q2 0 2 2v8M9 10a4 4 0 0 0 5 6",
  gallery:
    "M6 5q0-2 2-2h11q2 0 2 2v11q0 2-2 2H8q-2 0-2-2ZM3 8v11q0 2 2 2h12M6 15l4-4 3 3 4-5 4 5M11.5 7.5a1 1 0 1 1-2 0 1 1 0 1 1 2 0",
  settings:
    "M9 4l1-2h4l1 2 2 1 2-.2 2 3.4-1.2 2V14l1.2 2-2 3.3-2-.3-2 1-1 2h-4l-1-2-2-1-2 .3L3 16l1.2-2v-4L3 8l2-3.4L7 5ZM16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  box: "M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10M8 4.5l9 5",
  right: "M4 12h16m-7-7 7 7-7 7",
  back: "M20 12H4m7-7-7 7 7 7",
  up: "M6 15l6-6 6 6",
  down: "M6 9l6 6 6-6",
  check: "M5 12l4.5 4.5L19 7",
  detect: "M3 8V4h4m10 0h4v4M3 16v4h4m10 0h4v-4M10 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0M8 11h8m-4 0v4m-3 4 3-4 3 4",
  next: "M9 6l6 6-6 6",
  lock: "M5 11q0-2 2-2h10q2 0 2 2v8q0 2-2 2H7q-2 0-2-2ZM8 9V6a4 4 0 0 1 8 0v3M12 14v2",
  close: "M6 6l12 12M18 6 6 18",
  plus: "M5 12h14M12 5v14",
  minus: "M5 12h14",
  upload: "M12 16V3m-5 5 5-5 5 5M3 15v4q0 2 2 2h14q2 0 2-2v-4",
  skeleton:
    "M9 4a3 3 0 1 0 6 0 3 3 0 1 0-6 0M12 7v10m-5-7 5-1 5 1M8 13l4-1 4 1M6 9l-3 8M18 9l3 8M9 21l-1-5 4 1 4-1-1 5",
  wire: "M4 7l15-3-3 14-8 2ZM4 7l12 11M19 4 8 20M3 6h2v2H3zM18 3h2v2h-2zm-3 14h2v2h-2zm-8 2h2v2H7z",
  layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  adjust: "M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0M17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  heat: "M13 2c0 6-8 8-8 13a7 7 0 0 0 14 0q0-4-3-7l-2 3q2-5-1-9ZM9 18q0-2 3-4 3 2 3 4a3 3 0 0 1-6 0",
  fit: "M3 9V4h5m8 0h5v5m0 6v5h-5M8 20H3v-5M9 12h6M12 9v6",
  expand: "M9 3H3v6m12-6h6v6m0 6v6h-6m-6 0H3v-6",
  timer: "M10 2h4M12 6a8 8 0 1 1-.01 0M18 8l2-2M12 14l3-4",
  compare: "M12 2v20M8 5H4q-2 0-2 2v10q0 2 2 2h4M16 5h4q2 0 2 2v10q0 2-2 2h-4",
  pause: "M6 4h4v16H6zm8 0h4v16h-4z",
  play: "M6 3v18l14-9z",
  stop: "M5 5h14v14H5z",
  record: "M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5M12 8h.1",
  flip: "M3 11a9 9 0 0 1 16-5l2 3M21 4v5h-5M21 13a9 9 0 0 1-16 5l-2-3M3 20v-5h5",
  stand: "M10 4.5a2 2 0 1 0 4 0 2 2 0 1 0-4 0M12 7.5v6.5M8 10h8M12 14l-2.5 7M12 14l2.5 7",
  sit: "M8.5 4.5a2 2 0 1 0 4 0 2 2 0 1 0-4 0M10.5 7.5V14h5l2 6M10.5 10.5l4 1M6.5 10.5V17h7M7 17v3.5M13 17v3.5",
  auto: "M12 3l2.1 6.9L21 12l-6.9 2.1L12 21l-2.1-6.9L3 12l6.9-2.1Z",
};
export const icon = (key: keyof typeof paths) =>
  `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[key]}"/></svg>`;
export function mountIcons() {
  document
    .querySelectorAll<HTMLElement>("[data-icon]")
    .forEach((el) => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon as keyof typeof paths)));
}
