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
