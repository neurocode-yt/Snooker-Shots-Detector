# Un-Nooh vs Farakh Ajaib shot recovery

The saved timeline had 339 shots and 22 unmatched score updates. Review of the
original footage confirmed 21 missed pots and one foul. Four other live strokes
were missing near camera changes, including the frame-eight break-off and three
safeties. The clip at source 8357.40 s showed Ajaib placing the white by hand. The
actual break-off followed at about 8365.60 s.

The corrected **All shots** timeline has 364 clips. **Pots + fouls** has 247.
It includes the actual break-off as the frame-eight opener. The next stroke
remains in All shots. The repair keeps the source footage, uses the saved edit
boundaries where they still fit, and shortens the affected preceding clips to
avoid covering the same stroke twice.

All 22 reviewed score updates matched their corresponding contacts in both
timelines. The check used 14,836 saved scoreboard readings and 265 stable
score windows. Visual review covered those scoring windows and the additional
camera-change candidates.

## Detector change

The normal camera-return check depends on a longer rest and roll track in the
overhead view. In this broadcast a dissolve often left only one or two quiet
images in the new camera. The detector now verifies a short, coherent white-ball
launch at native cadence near the cut. When the new angle has only one quiet
sample, it also requires independent rest in the outgoing angle. Displacement
is measured within one camera, with nearby cue-tip evidence. The same check
runs on native footage decoded during scoring-gap refinement.

On saved native observations from the full match, the new check found nine of
the restored strokes after excluding already detected contacts. All nine passed
the existing contact screening and could be segmented from their saved source
windows. The remaining restored contacts came from visual source review. Tests
exercise real footage observations, the delayed foul, existing-shot deduplication,
and rejection of replay, handling, camera motion, and a stationary white.

- [Pots + fouls review manifest](../benchmarks/farakh_ajaib_source_review_20261129.json)
- [All shots review manifest](../benchmarks/farakh_ajaib_all_source_review_20261129.json)

## Export checks

Both MP4s matched the reviewed clip order, matched one near-contact frame per
clip to the source, and decoded end to end without audio or video errors. The
frame-eight break-off is at 21:45.04 in Pots + fouls and 36:00.20 in All shots.

| Export | Clips | Duration | Lowest frame luma correlation |
| --- | ---: | ---: | ---: |
| Pots + fouls | 247 | 24:50.08 | 0.999767 |
| All shots | 364 | 41:19.68 | 0.999762 |
