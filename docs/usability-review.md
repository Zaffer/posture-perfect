# Posture studio usability review

A separate AI reviewer tried a running build in Chromium with no access to the previous interface, design brief or code. The reviewer explored a sample without camera permission, paused it, inspected readings, compared poses, saved a capture, opened the gallery, selected a saved reference on a phone and returned to the source picker.

| What the reviewer noticed | Change made |
| --- | --- |
| “Front” appeared over a rear view, including in a saved image. | The label and snapshot now follow the orbit camera relative to the body. Comparison labels identify the shared viewing direction. |
| The capture introduced an unexplained score and small abbreviations. The gallery badge covered the text. | The report uses the same eight names as the studio. Source and media type share a single badge at the top of the thumbnail. |
| A phone showed shoulder tilt with little indication that more measurements existed. | The expandable bar shows “All 8” alongside the reading. |
| Technical terms replaced familiar labels in the angle simulator. | The plain name stays in the heading. The technical name appears below it. Diagram text is larger. |
| A saved reference name was cut off at 360 px. A tiny difference read −0.0°. | Shorter 24-hour timestamps fit the selector. Differences that round to zero lose the sign. |
| The estimate disclaimer was clipped on a laptop. | The reading panel tightens its spacing on shorter screens and scrolls independently. |

## Verification

- Check the source picker, consent, demo, overlay modes, pause, preset views and camera-free capture. Reopen the tab to check the distinction between saved consent and session-only images.
- Check a timed capture, compare against a saved reference, inspect a diagram, open the annotation tools, delete the capture and withdraw consent.
- Check simulated camera denial and retry, release of a simulated stream, local video analysis, recording and playback.
- Check viewport fit, tap targets, rotation and enlarged text. The browser matrix included 320 × 568, 360 × 640, 375 × 667, 390 × 844, 412 × 845, 500 × 830, 568 × 320, 640 × 360, 844 × 390, 768 × 1024, 1000 × 700, 1024 × 768 and 1366 × 768.

This was a simulated first-use review. Physical-device camera testing, screen reader testing and a five-person usability study remain open.
