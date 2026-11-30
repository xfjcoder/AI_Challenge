# Checking the ground-truth labels by hand

Goal: confirm that the red cross drawn from `frame_NNNNN.json` sits on the port the
policy was told to insert into, so a perception model can be trained on these labels.

## What a label is
Each `frame_NNNNN.json` stores the target port's pose in the camera frame and its pixel
position (`port_pixel`), computed from TF with the ground-truth policy running. The
point is the port frame origin, not the connector opening:

- **SC:** on the blue port body, near the opening.
- **SFP:** a fixed point inside the NIC card (over the heatsink/cage area), above the
  cage openings. That fixed offset is expected, not an error.

`port_in_frame = false` means the port is outside the image. Those frames show "OUT".

## Where the data is
`/home/cstu/AI_Challenge/datasets/collected/run_*/trial_NN/`
Sorted by name, run folder number *i* (0-based) is config `cfg_i`
(`datasets/configs/cfg_000i.yaml`, score in `datasets/loop/cfg_000i.score.txt`).
`trial_03` is always the SC trial; `trial_01` and `trial_02` are SFP.
`trial.json` in each trial folder says which module and port were targeted.

## How to view (run in your own terminal, it needs a display)
```
cd /home/cstu/AI_Challenge
python3 tools/view_labels.py datasets/collected/<run>/trial_03
```
Keys: `d` next frame, `a` previous, `q` quit. Contact sheet instead of a window:
`python3 tools/view_labels.py <trial_dir> --sheet /tmp/sheet.png`

List run folders in order: `ls -d datasets/collected/run_* | cat -n` (line 1 = cfg_0000).

## What to look at first (the interesting trials)
| Why | Config | Trial | Run folder (line number in the list) |
|---|---|---|---|
| SC, no insertion | cfg_0016 | trial_03 | 17th |
| SC, no insertion | cfg_0024 | trial_03 | 25th |
| SC, partial | cfg_0013, cfg_0018 | trial_03 | 14th, 19th |
| SFP, partial | cfg_0001 | trial_02 | 2nd |
| sim crashed after trial 1 | cfg_0025 | trial_01 only | 26th |

Then spot-check about five random trials of each type (SFP and SC), including at least
one with two cards or two SC ports on the board.

## Checklist per trial (step with `d`, look at about 10 frames spread over the trial)
1. **Right target:** with two NIC cards or two SC ports, the cross is on the one named in
   `trial.json` (compare `target_module_name`, e.g. `nic_card_mount_4`, with the config).
2. **Stable on the part:** the cross stays on the same spot of the card/port as the
   camera moves. If it slides across the board or jumps to another part, the label is bad.
3. **OUT frames:** "OUT" should appear only when the port really is off-screen. Normal at
   the start of a trial, when the camera sees only the board edge. Flag it if the port is
   clearly visible while the viewer shows OUT.
4. **Near the end:** when the plug is close, the plug may hide the port. The cross can
   sit on the plug. That's acceptable, but note how often.

## Recording the result
Write down for each trial: run folder, trial number, OK / bad, and the first bad frame
number. If more than a few trials are bad, send the list to Claude; the label generation
(`DataCollectPolicy._label`) is the first place to look.
