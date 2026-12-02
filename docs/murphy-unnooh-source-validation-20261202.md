# Shaun Murphy vs Thepchaiya Un-Nooh score and shot recovery

The saved All shots analysis had 297 records. The old score reader returned
13 readings in 10,297.536 seconds, leaving the scoring version empty. The
overlay uses dark points on white boxes between yellow name bars and a teal
frame counter. The new reader recognizes that geometry and its black turn
arrows. Both kinds of score cache are versioned so existing jobs can rescan.

The native scan returned 15,296 readings and 306 stable score windows. Review
of the source footage confirmed 52 missed pots and 13 missed non-scoring
strokes, including six break-offs. The review removed ten replay copies and one
referee handling clip. Two score updates claimed by replay copies now belong
to the corresponding live reds. One earlier clip was shortened to avoid
showing the next pot twice.

The reviewed timeline has 351 live strokes and verified bookends for all nine
frames. Pots + fouls selects 293 clips, including 277 pots, two fouls and 14
non-scoring frame bookends. One additional point appears at 3672.52 seconds
after a replay and cutaway. The source returns with the balls already settled.
That update is shown in the score details as having no visible contact.

A second detector change extends the native launch check to score-confirmed
gaps in a steady close-up. It requires four quiet observations of the white
in the same view, cue evidence and a coherent measured departure. The native
fixture recovers the red at source 5332 seconds without relying on a nearby cut.

The replay reader recognizes the animated red rack graphic. Between ordinary
score samples it checks for the brief wipe without moving the score sampling
clock. The full-source check detected 74 marker frames and 20 paired replays.
The recall pass leaves a one- to three-point increase unassigned when stable
turn evidence establishes that the earlier stroke belonged to the other player.
Larger updates can still represent foul awards.

The [source review manifest](../benchmarks/murphy_unnooh_source_review_20261202.json)
binds the 65 reviewed contact intervals to the exact source and prior analysis.

## Export verification

Both MP4s decoded end to end. Every exported clip was checked against the
same source interval, and both downloads returned a valid MP4 header on
the local server.

| Version | Clips | Duration | Lowest frame luma correlation |
| --- | ---: | ---: | ---: |
| All shots | 351 | 37:14.88 | 0.999767 |
| Pots + fouls | 293 | 29:16.08 | 0.999720 |
