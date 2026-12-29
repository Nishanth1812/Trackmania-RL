# Trackmania-RL brand guide

![Trackmania-RL banner](banner.png)

**Line:** Telemetry-only SAC for Trackmania 2020 — local 20 Hz Windows inference, remote Modal T4 training.

## Idea

The visual identity is a motorsport circuit survey sheet. Its primary graphic is not an illustration — it is the **actual recorded 1,291.3 m centerline** from `tracks/v1/route.npz` plotted on a survey grid with spawn and finish markers.

## Mark

- [mark.svg](mark.svg) — the recorded `tracks/v1` centerline in signal vermilion (`#dc3b26`) inside an asphalt square (`#131619`), with a chalk spawn dot and finish square.

## Colour

| Role | Hex | Use |
|---|---|---|
| Chalk paper | `#f3f1eb` | Survey sheet canvas |
| Asphalt ink | `#131619` | Primary headings, dark panels, mark field |
| Steel muted | `#525c64` | Coordinates, captions, metadata |
| Survey rule | `#d4d0c5` | Blueprint grid lines and dividers |
| Signal vermilion | `#dc3b26` | Track centerline, finish marker, status accents |
| Blueprint steel | `#256380` | Coordinate callouts, telemetry links |

## Typography

- **Display:** `Barlow Condensed` (700) for condensed motorsport headings and circuit labels.
- **Body:** `IBM Plex Sans` for engineering explanations.
- **Coordinates & config:** `JetBrains Mono` (`tabular-nums`) for shapes, rates, hashes, and CLI commands.

## Honesty rule

This repository is an active work-in-progress. Infrastructure, route recording, and Modal T4 GPU trainer verification are complete, while full live policy training (Phase J) has not been run yet. Never fabricate lap times, rewards, or convergence curves.

## Files

| File | Use |
|---|---|
| [mark.svg](mark.svg) | Favicon and square mark |
| [banner.png](banner.png) | README header (`1280×360`) |
| [social-preview.png](social-preview.png) | GitHub social preview and Open Graph card (`1280×640`) |
