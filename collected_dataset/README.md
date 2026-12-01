# Pilot recording

One session of sequence A (5 min baseline, 5 min exercise, 2 min break, 5 min meditation), recorded with an
Apple Watch.

- `person1/person1_seqA_samples.csv` - raw heart-rate samples: `t_s` (seconds from session start), `hr_bpm`.
  198 samples, roughly one every 5 s. Not included in this repository.
- `person1/person1_seqA.csv` - the same session as one mean per minute, with the phase of each minute.
- `person1/person1_seqA.png` - plot of the minute means.

`src/pilot_applewatch.py` reads the raw samples and writes `outputs/tables/pilot_P1_sessionA_summary.csv` and
`outputs/figures/pilot_P1_sessionA.png`.

The timestamps are relative to the start of the session and nothing else about the participant is stored.
