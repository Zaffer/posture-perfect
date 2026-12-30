# Posture Perfect design brief

## The experience

A person should be able to stand back from a device, see how their body is oriented, then step closer to understand one measurement or compare two poses. The body is the primary visual. Every control should help the person see, understand, or keep that view.

Design for three distances. At arm’s length, make permission and capture choices easy. From across the room, make framing feedback and the capture timer legible. Up close, show precise landmarks, definitions and uncertainty. Use neutral language throughout. This research demo estimates posture and cannot diagnose a condition. Avoid grades, ideal-body targets and red or green judgments.

## Priorities

1. **Trust and visibility.** Request consent before analysis. Keep the camera state obvious and stopping immediate. Make sure the person can see their entire pose.
2. **Useful geometry.** Fit the skeleton convincingly. Make the direction, magnitude and reliability of tilt understandable in one glance.
3. **Repeatable comparison.** Make it easy to freeze a good frame, compare like views and return to the same camera setup. Keep secondary preferences out of the way.

## Visual direction

Build a quiet photographic workspace. Use a warm off-white canvas (#F5F5F0), near-black ink (#182622), deep teal actions (#09665B) and a charcoal viewing surface (#14201F). Reserve bright cyan for active guides and amber for attention, always paired with a shape or message. Use a humanist sans serif with open numerals, 16 px body copy and tabular figures for measurements. Give the selected angle a 32–40 px readout. Use an 8 px spacing rhythm, fine dividers and modest 12–16 px corners on the viewer and sheets.

Keep the header slim with a small wordmark, research demo label and settings. Give the viewer the most space and contrast. Place one prominent action in reach of the thumb or pointer. Anchor labels to the edges on opaque backplates so they work over a white shirt or a dark room. Avoid floating panels across the body. Show a well-framed, representative demo pose on entry, with a visible Demo label and camera-off state.

## From first visit to review

**Enter.** Offer “Try demo” and “Use camera” together. Before starting either analysis, present a short plain-language consent step explaining the estimates, limitations, actual processing location, what is saved, who can access it and how to delete it. Keep any optional research sharing separate and off by default. Declining leaves the camera off and the explanation available. The demo uses sample material and never triggers a browser permission prompt. Request camera access only after consent and an explicit camera choice. A returning user can resume with saved preferences, but the camera always starts off.

**Frame.** Show the chosen source and a persistent “Stop camera” control while live. Fit the full image without stretching or cropping. Give one actionable prompt at a time, such as “Step back so both feet are visible” or “Hold still”. Use a subtle full-body framing outline during setup, then fade it once tracking settles. If access fails, offer instructions appropriate to the failure, a retry and the demo. On stop, release the camera and clear the live image.

**Inspect.** Place a labeled three-way control beside the viewer for Skeleton, Guides and Both. Start in Skeleton. Switching modes preserves framing, selected measurement, source and live or paused state. A separate Compare action opens reference selection. Keep capture and stop available without opening a menu.

**Capture.** Offer immediate capture and a hands-free countdown. Display large second marks away from the face and keep Cancel visible. If tracking fails during countdown, pause and explain how to recover. Freeze image, geometry and estimates from the same instant. Mark the result “Review” and make the actual camera state explicit. Offer Retake, Save and Discard. State the save destination and whether the photo is included before saving. Confirm success only once storage succeeds. On failure, keep the result available to retry.

**Return.** List saved results by date, view and source, clearly distinguishing samples. Open a result directly into review without camera access. Support comparison, deletion and a clear return to the viewer. Settings groups camera and mirroring, overlay appearance, storage and consent. Explain the effect of withdrawing consent, stop active analysis on withdrawal and provide separate controls for deleting stored results.

## What the viewer must communicate

- **Skeleton.** Render a shaded, warm ivory anatomical model with recognizable skull, spine, rib cage, pelvis and articulated limbs. Preserve natural proportions, joint connections and depth ordering as the person turns. Fit to tracked landmarks in image coordinates. Use soft shading, restrained transparency and a dark edge to keep the underlying person visible. Smooth jitter without letting bones trail movement. Fade uncertain segments instead of drawing confident guesses.
- **Guides.** Connect paired landmarks across shoulders and hips. Draw a trunk axis, a dashed vertical or horizontal reference and a small arc at the selected angle. Show direction in words, for example “Left shoulder higher · 4°”. Label the person’s left and right consistently through mirroring. Identify whether the baseline is the image edge or a calibrated level. An uncalibrated tilted camera can change the reading.
- **Both.** Reduce bone opacity and put guides above the model. Emphasize only the selected measurement. Keep labels outside the silhouette with short leader lines.
- **Measurements.** Start with shoulder tilt, hip tilt and trunk lean where supported by the current view. Each row pairs a name with a rounded value and direction. Selecting a row highlights the corresponding geometry and reveals the landmarks and baseline used. When a landmark disappears, replace its value with “Unavailable” and a recovery hint. Never substitute zero or leave an old number looking live.
- **Compare.** Let the person choose a sample or saved pose. Label both sources, align scale and orientation, and retain independent values alongside the difference. Explain which source the difference is measured from. Warn when views differ and withhold incompatible differences. Treat a reference as an example, never a prescription.

## Adapt to the available space

| Available space | Composition and behavior |
| --- | --- |
| Wide, roughly 1024 px and up | Viewer fills the left two thirds or more. A 300–360 px right column holds measurements and selected detail. Put viewing modes above the image and capture below. Compare uses equal-sized synchronized views. |
| Medium | Keep the viewer full width. Move measurements into a compact strip and expandable section below it. Use paired views only when landmarks remain readable. |
| Narrow, down to 320 px | Use a compact header, edge-to-edge portrait viewer and bottom controls above the safe area. Keep modes, capture and stop visible. Show one selected reading in a collapsed sheet. Expand for details with a clear close control. Compare switches between identically framed sources while keeping both readings visible. |
| Short landscape | Move primary controls to a side rail and collapse detail. Prioritize image height. Preserve session, pose selection and countdown across rotation. |

Use content fit to choose the layout. Never stretch the feed to fill a panel. Keep controls at least 44 × 44 CSS px, visible keyboard focus, text contrast of at least 4.5:1 and meaningful graphic contrast of at least 3:1. Provide text equivalents for the overlay, announce state changes without reading every frame and respect reduced motion.

## Acceptance checks

- A first-time visitor can inspect a demo, switch modes and review a capture with the camera permission prompt count at zero. Declining consent starts no analysis.
- A camera user can see whether the device is active and stop it in one action. Denial, missing hardware and interrupted access each have a usable recovery path.
- On a paused test frame, the same joint centers remain aligned across all three modes, resize, rotation and mirroring. An asymmetric pose keeps the correct named side. Covering a shoulder removes its dependent estimate.
- A person standing far enough back for a full-body view can read the framing cue and countdown. A saved capture reopens with matching image, overlays and readings. A discarded capture never appears in saved results.
- At 320 × 568, 844 × 390, tablet and desktop sizes, verify capture, comparison, retake and deletion with no clipped controls or horizontal page scrolling. Repeat with keyboard navigation and 200% text zoom.
- In a first-use test, at least four of five participants can identify which shoulder is higher, explain what the angle is measured against and tell whether their image has been saved without prompting.
