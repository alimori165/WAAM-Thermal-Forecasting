# Experimental assumptions retained in the final model

## Confirmed or strongly supported

- Current levels: 140, 180 and 220 A.
- Constant current, voltage, wire feed and travel speed within each build.
- ST37 substrate: 150 × 100 × 10 mm.
- Wall length: 150 mm; nominal height about 50 mm and width about 20 mm.
- Four thermocouples at 10 mm depth; two on each side at nominal offsets 20 and 40 mm.
- W1 used two opposite-direction overlapping passes per layer.
- W2 and W3 used one deposition pass per layer and an arc-off return.
- Interpass target about 200 °C, occasionally near 185 °C.

## Working assumptions, not surviving written logs

- D1 and U1 are the near channels; D2 and U2 are the far channels.
- Exact D-side/U-side physical left-right orientation is unknown.
- Approximate layer counts are 27, 26 and 24–25 for W1, W2 and W3.
- The `waam4 + waam44` set is the successful repeated W3 build; this is supported by chronology, event count and experimenter recollection.

All working assumptions are explicit in `configs/experiment.json` and should be
updated rather than silently changed if a laboratory log is later recovered.
