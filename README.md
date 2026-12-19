# defvuln: where is a defence exposed to an easy, dangerous pass?

Submission for the PySport x SkillCorner Analytics Cup 2.0. Challenge: Football. Edition: Europe. Only the provided SkillCorner data is used.

## Question and use case
For pre-match preparation / Opposition Analysis: in which moments of a game does the defence leave the ball carrier a dangerous passing option that is also easy to reach? Finding these situations in a game before looking at the video footage using Tracking and Event data. A possession is **exposed** when SkillCorner's `n_passing_options_dangerous_not_difficult` is at least 1. The outputs are a league-wide picture of when exposure happens and a short clip list for staff.

## Data and limits
The project covers 20 matches across 13 clubs (1–7 appearances per club), totaling 18,710 possessions with 10 Hz tracking. Around half of the players are detected in each frame, the rest are extrapolated, and far-side defenders are mostly unobserved. Exposure, "dangerous" and "difficult" are SkillCorner model outputs derived from the same tracking data, not independent ground truth. 

## Method
A match-blocked, out-of-fold logistic modelling approach for exposure using location, phase, defender score state, pressure and the **gap**: the x-distance from the carrier to the last defensive line. Confidence intervals bootstrap over matches (never frames), and signs are checked across odd/even match splits. Of all possessions, 12,067 are modelled; high block and disruption (zero positive labels), direct play, and gaps of 30 m or more are excluded.

## Results
- **Exposure matters for shots.** Shot rates climb from 5.7% at zero exposure (92% of possessions) to 24% with one option, 35% with two, and 51.5% at four or more, adding +0.013 (0.009, 0.018) out-of-fold AUC over context alone.
- **Gap.** In block phases, exposure drops from 25.0% under 5 m to 0.2% at 30–40 m (Figure 1, descriptive; the transition panel's bump from under 5 m to 5–10 m is not supported by the adjusted model). Adjusted for location and context, a gap under 5 m adds +12.0 pp against 10–20 m. Adding the gap lifts AUC from 0.820 to 0.837 and improves log loss by 0.0092 (0.0062, 0.0121), with no phase-specific gap effect.
- **Phase.** Relative to medium block, adjusted exposure is higher in quick breaks (+20.5 pp), transitions (+17.8), low block (+10.0), and set plays (+6.0)—though quick breaks and set plays suffer weak overlap and warrant caution. Trailing (+5.1 pp) and leading (+3.7 pp) sides sit above level.
- **Replication.** 21 of the 22 plotted estimates keep their sign in both halves (25 of 27 with the pressure terms); the exception is the 5–10 m gap in transitions, where one match carries most of the leverage. No sign flips when one match is left out (Figure 2).
- **Shots are mostly location.** Field position accounts for a median 94% of shot excess in 18 situation cells versus 1% for exposure. Unexplained transition/quick-break excess partly reflects phase definitions, and gap adds little beyond exposure for shots (+0.002; 0.000, 0.005).

![Figure 1: exposure and shot rate by gap to the last line](results/bridge_fig_gap_curves.png)
*Figure 1. Exposure and shot rate by gap within phase and x-third (95% CI over matches; cells with n < 100 or fewer than 8 matches omitted). Descriptive, not adjusted.*

![Figure 2: adjusted effects and odd/even replication](results/readme_fig2_candidate.png)
*Figure 2. Adjusted effects, with the odd/even replication.*

## Null results and limits
- Club-level traits remain unproven: across 12 clubs (2–7 games), split-half correlations are 0.44 for exposure residuals and -0.15 for shot residuals.
- The tracking features tried (scripts 11 and 12) added nothing that could be established.
- Danger labels lean heavily on depth (31.5% behind the line, 9.3% at 10–20 m, 1.1% at 20–30 m), so part of the gap effect is mechanical.
- All estimates are conditional associations, not causal. Opponent quality is not controlled.

## Clips
`19_clip_miner.py` exports PNG and GIF strips from tracking frames under explicit rules (expected, unexpected, no_option, contrast pairs, and set-piece shots). The coach cut (`python scripts/19_clip_miner.py`) selects 10 clips in three SkillCorner phase categories (5 Organized defence, 3 Defensive transitions, 2 Set pieces; adjustable with `--n-organized`, `--n-transitions`, `--n-setpieces`), at most one per match, with a fixed seed (0). Clips flag review candidates rather than proven mistakes, use event clocks with unverified broadcast offsets, and support single-game runs via `--match-id`. Terminology lives in `GLOSSARY.md`.

## Lessons
Repeating `event_id` values across matches initially produced a spurious 99.7% engagement rate until it keyed joins on `match_id + event_id` — a reminder to audit "too clean" metrics on real data.

## Run
`pip install -r requirements.txt`, fetch the data as described in `defvuln/data.py`, then run in this order: `python scripts/17_exposure_shot_bridge.py`, `python scripts/18_gap_model_and_replication.py` (`--boot 300` for a quick pass), `python scripts/19_clip_miner.py`, `python scripts/20_video_figures.py` (writes README Figure 2 and the candidate video figures). Scripts 04, 05 and 13-16 are the import chain of 17-18. Script 11 and 12 back the tracking null. All the other scripts are exploratory and not needed to reproduce the results. For macOS: with python.org Python, run Install Certificates.command once if downloads fail with CERTIFICATE_VERIFY_FAILED. MIT licence (`LICENSE.md`).
