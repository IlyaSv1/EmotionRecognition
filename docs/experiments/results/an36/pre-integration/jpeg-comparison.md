PASS: identical environment, sample identities, labels and JPEG inputs across models.

| Condition | Original correct | V35 correct | AN36 correct | Original changed | V35 changed | AN36 changed |
|---|---:|---:|---:|---:|---:|---:|
| clean | 20/24 | 21/24 | 23/24 | 0 | 0 | 0 |
| jpeg_75 | 20/24 | 21/24 | 23/24 | 0 | 0 | 0 |
| jpeg_50 | 20/24 | 21/24 | 23/24 | 0 | 0 | 0 |
| jpeg_25 | 20/24 | 21/24 | 23/24 | 0 | 0 | 0 |

| Mode | Clean F1 (fixed 7, original labels) | Clean F1 (fixed 7, corrected labels) | Corrected clean correct |
|---|---:|---:|---:|
| original | 0.511738 | 0.456698 | 19/24 |
| v35 | 0.609462 | 0.568027 | 21/24 |
| an36 | 0.708075 | 0.666667 | 23/24 |

Clean classification errors (original / corrected labels):

original:
  utemo_angry_actor7_001.mp4 frame=76 GT=angry/angry pred=disgust
  utemo_angry_actor7_001.mp4 frame=92 GT=angry/angry pred=disgust
  utemo_angry_actor8_002.mp4 frame=0 GT=neutral/neutral pred=sad
  utemo_disgust_actor9_004.mp4 frame=0 GT=neutral/neutral pred=happy
  utemo_surprise_actor3_009.mp4 frame=120 GT=neutral/surprise pred=neutral

v35:
  utemo_angry_actor7_001.mp4 frame=76 GT=angry/angry pred=disgust
  utemo_angry_actor8_002.mp4 frame=0 GT=neutral/neutral pred=angry
  utemo_surprise_actor3_009.mp4 frame=120 GT=neutral/surprise pred=fear

an36:
  utemo_surprise_actor3_009.mp4 frame=120 GT=neutral/surprise pred=fear

Fixed detected crops only; no detector robustness or independent generalization claim.
Clean counts are a regression check, not proof of per-sample equivalence to frozen replay.
