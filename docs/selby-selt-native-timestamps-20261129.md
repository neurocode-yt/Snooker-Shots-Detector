# Selby–Selt score scan recovery

The cleaned match has a valid first video presentation timestamp of 0 seconds.
FFprobe then reports 0.04, 0.08, and 0.12 seconds. OpenCV 4.10 on this Windows
installation reports -0.04 seconds for the opening decoded image in both its
automatic and software capture modes, then agrees with FFprobe. The native
sampler previously aborted on that first negative reading, before the score
scan saved any observations.

The sampler now discards one negative opening image within a nominal frame of
zero and keeps the original sampling schedule. Later samples still use decoded
presentation timestamps. Duplicate, backward, and non-finite timestamps and
incomplete reads still fail with the saved checkpoints available.

The production score scanner completed the full 14,756.848-second cleaned match
and saved 58 score readings. The completed scan was saved to the resumed job
after matching its source and configuration signature. Regression tests cover
native cadence, the half-second score sampling clock, and malformed or
incomplete streams after the opening image.
