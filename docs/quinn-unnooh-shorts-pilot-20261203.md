# Thepchaiya Un-Nooh vs Fergal Quinn Shorts pilot

The pilot used the reviewed timeline from December 2, 2026,
job 20261202-201640-f72dd713. The saved timeline contains 167 stroke records.
The pots-and-fouls export includes 111. The first pass ranked all 167,
including strokes automatically skipped by the export filter.

## Selection

| Pick | Saved shot | Source time | Why it made the cut | First-pass rank within category |
|---|---:|---:|---|---:|
| 1 | 65 | 49:01.44 | Un-Nooh wins the frame on the final black, from 56–59 down to 63–59. | 1 of 100 pots |
| 2 | 120 | 1:24:20.04 | Un-Nooh sends the yellow down-table and leaves the white tight to the far cushion behind the brown. | 55 of 59 non-scoring or unconfirmed strokes |
| 3 | 154 | 2:01:36.54 | Un-Nooh cuts a long red into the far-left corner and sends the white back up-table. | 14 of 100 pots |
| 4 | 40 | 29:25.32 | Un-Nooh pots the brown from near the far end of the table to close the deficit to 48–49. | 6 of 100 pots |
| 5 | 38 | 28:11.50 | Quinn cuts the green into the left middle and takes the white around the table for position. | 10 of 100 pots |

The metadata pass organizes candidates into pots, fouls, unattributed score
changes, and non-scoring review. At 15 per category it surfaced four of the
five picks within 38 candidates. A broader source-footage review found the
safety at #120. It also rejected #130, a saved scoring record whose footage
shows the green still moving from the preceding stroke. These are measurements
against this pilot's editorial choices on one match. The final order came from
source review of shot difficulty, stakes, and visual clarity.

The safety's saved clip ends while the yellow is rolling. The reviewed clip
extends into its finish. The intervening #121 record marks the same moving-ball
tail. The next visible stroke is Quinn's escape about 41 seconds after #120.
The clips for #38 and #40 continue long enough to show the payoff and score
update. #65 ends after the score updates, before the next frame setup obscures
the finish.

## Reproduce

Run from the repository root with the saved job and source video present.
The first command produces the shortlists. The second renders the
[reviewed selection](../benchmarks/quinn-unnooh-shorts-pilot-20261203.json)
with the existing vertical Shorts renderer.

~~~powershell
python -m tools.shorts_shortlist data/jobs/20261202-201640-f72dd713/timeline.json --per-bucket 15
python -m tools.render_shorts_selection data/jobs/20261202-201640-f72dd713/timeline.json benchmarks/quinn-unnooh-shorts-pilot-20261203.json data/outputs/quinn-unnooh-shorts-pilot
~~~

Each MP4 contains one visually reviewed stroke, with the original broadcast
audio, on a 1080 × 1920 canvas. All five H.264/AAC clips decoded to completion.
The video panels were compared against the corresponding source footage roughly
every tenth of a second. The lowest luma correlation across 516 sampled frames
was 0.999884.


## Automated Best Shots check

The automated detector starts from this project's 167 saved shot records.
It looks for a visible cue-ball launch, projects usable wide views onto the
table plane, and measures the cue and object-ball paths. Score changes add
context when they can be attributed to the stroke. The ranking favours
different passages of play when several nearby defensive shots have close
scores.

~~~powershell
python -m tools.detect_best_shots data/jobs/20261202-201640-f72dd713/timeline.json --limit 5
~~~

| Rank | Shot | Source cue time | Visible evidence |
|---:|---:|---:|---|
| 1 | 122 | 1:25:01.44 | Quinn plays the white off the right cushion to reach the blocked yellow. |
| 2 | 65 | 49:01.44 | Un-Nooh pots the black to win the frame 63–59. |
| 3 | 163 | 2:04:14.20 | Un-Nooh goes off the left cushion to reach the pink from behind the black at 54–54. |
| 4 | 8 | 11:37.70 | Un-Nooh cuts the red into left middle and takes the cue ball around the cushions. |
| 5 | 120 | 1:24:20.04 | Un-Nooh leaves the white behind the brown and sends the yellow down-table. |

The scan confirmed a visible launch for 115 of 167 records. The first API
request took 129 seconds on the test workstation. A cached request for the
same timeline returned its top five in 0.06 seconds.

The manual pilot's other three picks (#38, #40, and #154) also passed the
automatic highlight threshold. #121 and #130, both rolling tails, were
excluded. The saved score change associated with #96 combines points from
separate strokes, and the automatic ranking leaves this ambiguous record
out of the safety category.

On a second broadcast, a four-stroke Murphy–Un-Nooh spot check surfaced
the score-changing blue at #237 and the late black at #80. This checks a
different camera layout and a close-up finish.


## Player filter check

The app read Thepchaiya Un-Nooh and Fergal Quinn from the broadcast score
strip. The reviewed project's 111 included shots contained 67 attributed to
Un-Nooh, 37 attributed to Quinn, and seven that remained under **All players**.
The filtered Best Shots returned the comeback black (#65) and safety (#120)
for Un-Nooh, and the cushion escape (#122) for Quinn. The earlier 44-clip batch
also supported browsing by player. Its file list contained 22 clips assigned to
Un-Nooh, 13 assigned to Quinn, and nine without an established striker.
