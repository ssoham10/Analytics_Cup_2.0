# Glossary

Terms used in the code, the clip file names, the PNG/GIF titles, the CSV columns and the video. One spelling everywhere.

## Data and its limits
- **SkillCorner model output**: many columns (the passing-option counts, `dangerous`, `difficult_pass_target`, `overall_pressure_start`, EPV, xthreat) are computed by SkillCorner from the same tracking. They are not independent observations.
- **detected / extrapolated**: SkillCorner broadcast tracking detects about half of the players; the rest are extrapolated. In the clips a filled dot is detected and a hollow dot is extrapolated.
- **event clock**: `time_start` of the event, shown as period + mm:ss (`P2 82:04`). It equals the tracking clock (checked: offset 0.0 s). Its offset to broadcast footage is **unverified**: check it on one known event before using it to find a moment in video.
- **possession**: one `player_possession` event. The defending team is the other team of the match.

## Exposure
- **exposure**: `n_passing_options_dangerous_not_difficult` at the possession, i.e. the number of teammates SkillCorner labels as a dangerous, not difficult passing option (`expo_count`). The label is largely positional: dangerous options are rare more than 20 m behind the carrier's line distance.
- **exposed**: `expo_count >= 1` (`expo_flag = 1`). **not_exposed**: `expo_count = 0`.
- **gap**: x-distance from the ball carrier to the last defensive line (second-deepest defender, goalkeeper included), `delta_to_last_defensive_line_start`. Positive means the line is ahead of the carrier.
- **p_expo_situation**: out-of-fold (by match) probability that a possession is exposed, given location, defensive phase, score state and pressure.
- **p_expo_geometry**: the same probability with the gap added.
- **modelled**: one of the 12,067 possessions used by script 18. Excluded: gap 30+ m, `defending_direct`, `disruption`, `high_block` (SkillCorner never sets the dangerous label there).

## Clip roles
- **expected**: an exposed possession with a HIGH `p_expo_geometry`: a dangerous easy option where the model usually finds one.
- **unexpected**: an exposed possession with a LOW `p_expo_geometry` and gap < 20 m: the model expected little, yet an option existed. This means unexplained by the model, **not** a defensive error. Clips with p < 0.05 still carry a label-quirk caveat. Gaps of 20 m or more are excluded because exposure there is mostly a label artefact (about 1% of options are dangerous at 20-30 m).
- **no_option**: a shot-ending possession (`end_type` = shot) with `expo_count = 0`: a shot without a dangerous easy passing option (direct shot or carry the pass-option lens cannot see). Not a defensive failure.
- **set_piece_shot**: a shot-ending possession in `defending_set_play`. The exposure lens does not apply to dead balls, so exposure is ignored.
- **contrast**: two possessions in the same match, same defending team, same phase group and x-third, gap within 3 m; one exposed (role `exposed`), one not (`not_exposed`). Matched on **situation, not outcome**: the exposed one may have no shot and the other may (match 1996436: 8_764 vs 8_768).

## Phase categories (SkillCorner labels, not a judgement of how well the defence was organised)
- **Organized defence**: `low_block`, `medium_block`, `high_block`.
- **Defensive transitions**: `defending_transition`, `defending_quick_break`.
- **Set pieces**: `defending_set_play`.
- **Other phases** (`chaotic`, `defending_direct`, `disruption`) stay in the tables, not in the clip cut.

## Selection rules (script 19, fixed seed)
**20-game dataset (coach profile)**
1. The expectation models are fitted out of fold by match on all 20 matches (script 18).
2. Within a category, expected = highest `p_expo_geometry` among exposed possessions; unexpected = lowest among exposed possessions with gap < 20 m.
3. no_option, contrast pairs and set_piece_shot are seeded random draws among eligible rows (no_option and set_piece_shot need `end_type` = shot). Dead-ball possessions are excluded from the exposure-based roles.
4. Candidates are walked in order and skipped, with the reason logged, when the carrier is more than 1 m from the event position, fewer than 50% of the outfield defenders are detected, or the match already has a clip.
5. At most one clip per match (a contrast pair counts once).
6. `--n-organized / --n-transitions / --n-setpieces` set clips per category. Roles fill in the order expected, unexpected, no_option, contrast (a pair = 2 clips), repeating round-robin. Underfilled slots are logged.

**Single game (`--match-id`, optional `--defending-team`)**
- Candidates come from that match only. The one-clip-per-match rule becomes: no clip within `--min-gap-s` (60 s) of another in the same period, and one clip per `phase_index`.
- `p` comes from the out-of-fold models trained on the other matches, so ranks are relative to the league distribution, not to that game.
- Only the 20 scored matches are available. Small strata mean underfilled slots (logged).

## Clip files
- Folder: `results/clips_coach/<category>/` (single game: `clips_coach_match_<id>/`). The folder is cleared at the start of each render.
- File name: `<rank>[_exposed|_not_exposed]_<role>_<match_id>_P<period>_<mm>m<ss>s_<event_id>.png` and `.gif`.
- **Window**: from 5 s before the possession start (defensive transitions and set pieces, to show the turnover or the delivery; 1 s for the other clips) to 1 s after the possession end (event `frame_end`), at most 15 s after the start. `t = 0` is the possession start. On one shot clip the shot itself still fell just outside the window, so treat the end of a clip as approximate.
- `clip_selection_coach.csv` and `clip_manifest_coach.csv` carry `clock` and `caveat`.
- **caveat**: set for unexpected clips with p < 0.05 (low expectation; check the clip) and for contrast pairs (matched on situation, not outcome).

## What the clips are not
- They come from the provided tracking frames only, not from video.
- They are candidate moments for film review: SkillCorner model outputs plus our out-of-fold expectations. They are not verified defensive errors.
- Selection depends on SkillCorner event fields: `attacking_side`, `end_type`, `phase_index`, `frame_end`, `last_defensive_line_x_start`, the passing-option links and the phase labels.
