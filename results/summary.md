| Run | Model | Dataset | N ucapan | WER % (CI95) | CER % (CI95) | RTF |
|---|---|---|---|---|---|---|
| scratch_bigru_en | models/asr_scratch_en.pt | fleurs:en_us/test | 500 | 95.59 (94.58-96.72) | 49.33 (48.49-50.21) | 0.007 |
| scratch_bigru_fleurs | models/asr_scratch_id.pt | fleurs:id_id+en_us/test | 500 | 92.05 (90.79-93.38) | 40.13 (38.96-41.36) | 0.017 |
| scratch_bigru_id | models/asr_scratch_id.pt | fleurs:id_id/test | 500 | 90.38 (88.41-92.53) | 32.68 (31.41-33.95) | 0.007 |
