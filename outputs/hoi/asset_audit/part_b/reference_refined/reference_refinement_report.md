# Reference Motion Refinement Report

## Result

Created `reference_refined.npz` from the supplied Part B reference. The source NPZ was not modified.

- Source SHA256: `bbbb40a49ccdd47f474bf43f75260a91361eac2ab3f3d9e54574d206996ad61b`
- Refined SHA256: `f6ba446c16e71ab3cffb09ec015ca9a224305f6ac82d01f3631d4d5990a5b5d7`
- G1 XML SHA256: `febdcbeffbbf84051556ae41a5ac1b43fb479a5d76bdb3f54824dbc2721c20aa`
- Frame count / FPS: 840 / 50
- Refinement range: frames 430–490 inclusive

## Method

The supplied G1 MuJoCo XML was used to reconstruct forward kinematics. The original reference passed full-frame FK comparison across all 840 frames (maximum position error 8.292e-08 m; maximum orientation error 8.294e-08 rad).

Both wrist EEF points were constrained to remain approximately fixed in the moving Box frame. Stable target locations were estimated as robust medians from frames 430–455 and 465–490, excluding the observed transient around frames 456–464. Each arm's seven joints were adjusted with bounded IK, original-pose regularization and temporal smoothness. A 1.5-frame Gaussian smoothing was applied to the joint corrections. The first and last five frames use a quintic blend to preserve boundary continuity.

## Quantitative result (frames 435–485)

| Metric | Left hand before | Left hand after | Right hand before | Right hand after |
|---|---:|---:|---:|---:|
| Box-local EEF X std | 4.43 mm | 0.27 mm | 10.37 mm | 0.51 mm |
| Box-local EEF Y std | 8.66 mm | 0.63 mm | 12.27 mm | 0.88 mm |
| Box-local EEF Z std | 12.41 mm | 0.93 mm | 26.68 mm | 2.90 mm |
| Max radial deviation from median | — | 4.38 mm | — | 7.88 mm |

## Preserved data

- Box position and quaternion: unchanged.
- `object_contact` desired-intent labels: unchanged.
- Robot root and lower-body joint positions: unchanged.
- All joint positions outside frames 430–490: unchanged.
- All body poses outside frames 430–490: unchanged.
- Velocity fields were recomputed using the same 50 Hz finite-difference convention; only frames 429–491 were updated because of the derivative stencil.

## Validation

- Joint limits: PASS.
- Full-frame FK consistency after editing: max position error 8.356e-08 m; max orientation error 8.294e-08 rad.
- Quaternion normalization: PASS.
- Original reference integrity: preserved.
- Physical contact / collision / support validation: NOT PERFORMED.

This artifact is a kinematically refined reference, not evidence that the edited motion is physically contact-feasible in the current M6.5 scene. Review it in the display-only viewer before using it for any training or physical gate.
