# Privacy Notice

**Posture Perfect — technology demonstration**

Effective date: 30 December 2026
Operator: the maintainer of this project, who publishes on GitHub as [Zaffer](https://github.com/Zaffer) and is based in Ontario, Canada ("the Operator")
Contact: [open an issue on GitHub](https://github.com/Zaffer/posture-perfect/issues)

---

## Summary

- The Demo runs entirely in your browser. **Your camera image, your video files, your body measurements, and your results are never sent to the Operator.** The Operator has no server that receives them and no way to see them.
- There are **no accounts, no analytics, no advertising, no tracking cookies**, and nothing is sold or shared.
- Your browser does **download files from third-party servers** to make the Demo work. Those servers see ordinary connection details such as your IP address. This is the one way information about you leaves your device, and it is described in section 3.
- The Demo is a non-commercial technology demonstration and research project. See the [Terms of Use](TERMS.md).

This notice describes what the Demo's code actually does. It is provided for transparency and is not an admission that any particular privacy law applies to the Operator or the Demo.

## 1. What stays on your device

Everything below is handled in your browser's memory on your own device, and is not transmitted anywhere by the Demo:

| What | How it is used | When it goes away |
| :--- | :--- | :--- |
| **Live camera image** | Read frame by frame, run through pose-estimation models in your browser, and drawn back to your screen. Audio is not requested. | Each frame is discarded as later frames arrive. Nothing is kept after you close or reload the page. |
| **Video file you load** | Read directly from your device by your browser. It is not uploaded. | When you close or reload the page. |
| **Body landmarks, angles, scores, and other output** | Calculated from the image and shown on screen. | When you close or reload the page. |
| **Height, optional widths and skeleton reference** | Fit the 3D figure. You choose the reference yourself. | When you close or reload the page, unless you choose “Remember fit on this device”. |
| **Optional camera height estimate** | Uses the lens height you enter, temporary silhouettes and pose landmarks. | The camera stops after estimation or cancellation. Lens height stays in this tab until you reload or close it. |
| **Photos, recordings, and annotations you capture** | Held in the page's memory so you can view, mark up, and download them. | When you close or reload the page, unless you download them. |

**Downloads.** If you press a download button, or turn on "auto-save captures", your browser saves the file to your own device. From then on that file is yours to look after. It may show you, your body, your surroundings, and the Demo's output about you. The Operator never receives it.

## 2. What the Demo stores in your browser

The Demo saves settings and app files on your device so that it loads faster, can work offline, and does not ask you to accept the Terms on every visit. None of it is sent to the Operator.

| Stored item | Where | Purpose |
| :--- | :--- | :--- |
| Machine-learning model files | Browser private file storage (OPFS) | Avoids re-downloading large model files. |
| App files and runtime files | Browser cache storage, managed by the Demo's service worker | Faster loading and offline use. |
| The version of the Terms you accepted | Browser local storage, key `pp_terms_accepted` | So you are not asked again until the Terms change. |
| Standing or sitting mode | Browser local storage, key `pp_posture_mode` | Restores the posture mode. |
| Optional fit | Browser local storage, key `pp_skeleton_fit_v1` | Restores your height, selected reference and any widths you entered, only if you opt in. |
| Installed app shortcut, only if you install it | Your device | Lets you open the Demo from your home screen. |

The Demo does not set cookies. Anyone using this browser profile can see a saved fit. Use **Settings → Forget saved fit** to remove it. Withdrawing consent also clears the saved fit.

**To remove everything:** use "Clear model files" in the Demo's settings for the model files, and clear this site's data in your browser settings for the rest. Uninstall the app shortcut the same way you remove any other app.

## 3. What leaves your device: connections to third parties

When you open the Demo, and again when you pick a pose engine, your browser fetches files from servers run by other companies. As with any web request, each server receives your **IP address**, basic **browser and device details** (such as the user-agent string), the **address of the file requested**, and the **time**. Depending on your browser, it may also learn the address of the page that made the request.

**No camera image, video, measurement, or result is included in any of these requests.**

| Third party | What your browser fetches | Their privacy information |
| :--- | :--- | :--- |
| **Cloudflare** (site hosting) and **GitHub Pages** (mirror) | The Demo's own pages and code | [Cloudflare](https://www.cloudflare.com/privacypolicy/) · [GitHub](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement) |
| **Cloudflare R2** (`r2.dev`, a file bucket in the Operator's Cloudflare account) | Larger pose-model files | [Cloudflare](https://www.cloudflare.com/privacypolicy/) |
| **jsDelivr** (`cdn.jsdelivr.net`) | Runtime files for the pose and inference libraries | [jsDelivr](https://www.jsdelivr.com/terms/privacy-policy-jsdelivr-net) |
| **Google** (`storage.googleapis.com`) | MediaPipe pose-model files | [Google](https://policies.google.com/privacy) |
| **GitHub** (`github.com`), only if you follow a link to these documents, the source code, or the issue tracker | The page you opened | [GitHub](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement) |

These companies are independent of the Operator and handle that connection data under their own policies. They may be located, and may process data, outside your country, including in the United States. The Operator does not control them.

**What the Operator can see.** Hosting providers may show the Operator aggregate traffic figures, such as the number of requests or the countries they came from. The Operator does not receive, request, or try to obtain information that identifies individual visitors, and does not combine anything with other data to identify anyone.

## 4. Other people

Do not point the camera at, or load a video of, any other person without their agreement, and never a child. If you do, you alone are responsible for that person's privacy and for every law that applies to what you did. The Operator has no access to their information and no relationship with them.

## 5. Health-related information

The Demo's output is about your body, and you may regard it, and any captures you save, as sensitive. It never leaves your device unless you save and share it yourself. The Demo is not a medical device and its output is not health information you should rely on. See the [Disclaimer](DISCLAIMER.md).

## 6. Children

The Demo is not for anyone under 18 or under the age of majority where they live. The Operator does not knowingly collect information from anyone, including children.

## 7. Where the Demo is not offered

The Demo is not offered or directed to people in the European Economic Area, the United Kingdom, Switzerland, or the Province of Québec, and the [Terms of Use](TERMS.md) do not permit people there to use it.

## 8. If you contact the Operator

The contact route is the project's [public issue tracker on GitHub](https://github.com/Zaffer/posture-perfect/issues). Anything you post there is visible to everyone and is handled by GitHub under its own policies. Do not include personal or health information.

## 9. Changes

The Operator may update this notice by posting a new version with a new effective date. If the Demo's code changes in a way that affects what is described here, this notice will be updated to match.
