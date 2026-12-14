# Bounded CRIA force-observability audit

## Scope and freeze

This is a retrospective archive audit of released Franka FR3 demonstrations. It tests whether one force sample per 30 Hz control frame can miss a force-threshold excursion present among the released within-frame 120 Hz samples, and whether one per-frame peak-hold scalar preserves that measured maximum. It does not test command-budget scaling, same-command replay, active/passive interventions, robot safety, or causal effects.

Source is `Joringell/CRIA` at dataset commit `af288f2a470189c3991db73873f9d64171620a43`. Use only action/state Parquet and the task `info.json` and `tasks.jsonl` metadata for `insert/insert_ni`, `press/press_switch1`, and `wipe/wipe_board`. Do not retrieve or read any video. License stated on the pinned dataset card is CC BY 4.0. The frozen design manifest records every selected Parquet path, expected byte size, Git LFS SHA-256, and metadata SHA-256 before outcome scoring. Total source bytes may not exceed 80,000,000.

For each task, sort its Parquet episodes by SHA-256 of the ASCII string `cria-e10-bounded-v1|<task-path>|<six-digit-episode-index>`. The first 12 are calibration and the next 24 are heldout. Selection uses task and file identity only. Do not replace an episode after seeing its force values or labels. Report unavailable, corrupt, or schema-invalid selected files against the frozen roster.

## Frozen signals and comparisons

Use `observation.state.wrench_raw_chunk`, `observation.state.wrench_chunk_valid_len`, `timestamp`, and `action`. For each control-frame row, truncate the wrench chunk to its valid length; never score padding. The force magnitude is the Euclidean norm of the first three released wrench components. Torque is not mixed into the force norm. A frame with invalid length, nonfinite valid values, or malformed shape is an error and remains reported; do not impute.

The within-frame reference is the maximum force magnitude over all valid 120 Hz readings in the chunk. The primary point-sample comparator takes the last valid reading in each exported 30 Hz frame chunk, then uses its maximum across the episode. This is the endpoint-aligned one-sample proxy; the archive does not retain within-chunk timestamps, so it is not claimed to be an independently logged 30 Hz force channel. As a phase sensitivity, also evaluate each fixed within-chunk index 0–3 using only frames with that valid index; report the exact frame opportunity denominator for every phase.

The peak-hold comparator exports one maximum-force scalar per 30 Hz frame after taking the maximum over that frame's valid within-chunk samples. It therefore has the same exported scalar count as the point comparator but uses the higher-rate readings internally. Treat it as an archival compression comparator, not as an independently measured or free hardware implementation.

For each task, set a descriptive threshold to the nearest-rank 95th percentile of all calibration-frame within-chunk maxima: sorted element `ceil(0.95*n)`, one-indexed. Do not call this a safety limit. On heldout episodes, report (i) frame opportunities with within-chunk max strictly above threshold, (ii) missed opportunities where the point sample is at or below threshold, (iii) the analogous peak-hold misses, (iv) episodes with at least one missed opportunity, and (v) continuous per-episode peak shortfall. Report every task separately and pooled counts with task-specific thresholds. No inferential claim treats frames as independent; results are descriptive counts over episodes.

## Validation and limitations

Verify each downloaded file against the frozen LFS SHA-256 and size. Verify task/episode identifiers, finite monotone timestamps, nominal 30 Hz frame spacing, chunk shape, and valid lengths. Archive raw file hashes, per-task episode outcomes, frame denominators, invalid rows, and exact code version. Preserve the stated `episode_label`, `frame_label`, `interaction_label`, and `source_id` only as descriptive metadata; they do not define the primary force threshold.

The 120 Hz samples are the dataset's released sensor measurements, not a certified continuous-time reference. Results are limited to these demonstrations, sensor processing, and sampling alignment. CRIA has action/state observations but no randomized same-command reset/replays or crossed active/passive conditions, so this audit cannot validate the paper's causal selection–compensation claim.
