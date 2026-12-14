| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `glm-ocr-table` | dense_table | 18/18 | 8.616 | 7.0 | 0.2935 | 0.8000 | 1.3701 | 48.5 | 3490 | 2285 |
| hard | warm | `glm-ocr-text` | dense_table | 18/18 | 6.186 | 9.7 | 0.0000 | 1.0000 | 0.0000 | 37.9 | 3490 | 2505 |
| hard | warm | `glm-ocr-text` | mixed_fineprint | 18/18 | 5.991 | 10.0 | 0.1172 | 0.7778 | 0.1274 | 37.6 | 3490 | 2505 |
| hard | warm | `glm-ocr-text` | noisy_receipt | 18/18 | 3.988 | 15.0 | 0.0000 | 1.0000 | 0.0000 | 50.7 | 3490 | 2505 |
| hard | warm | `glm-ocr-text` | two_column | 18/18 | 4.796 | 12.5 | 0.0789 | 0.8571 | 0.0789 | 29.9 | 3490 | 2505 |
| parity | cold | `glm-ocr-text` | degraded | 10/10 | 11.074 | 5.4 | 0.0000 | 1.0000 | 0.0000 | 15.1 | 3490 | 2361 |
| parity | cold | `glm-ocr-text` | digital | 10/10 | 11.056 | 5.4 | 0.0000 | 1.0000 | 0.0000 | 15.0 | 3490 | 2672 |
| parity | cold | `glm-ocr-text` | scan | 10/10 | 11.069 | 5.4 | 0.0000 | 1.0000 | 0.0000 | 14.8 | 3490 | 2462 |
| parity | warm | `glm-ocr-json-invoice` | degraded | 10/10 | 4.259 | 14.1 | 1.1391 | 0.0000 | 1.1826 | 25.8 | 3490 | 2695 |
| parity | warm | `glm-ocr-json-invoice` | digital | 10/10 | 4.237 | 14.2 | 1.1391 | 0.0000 | 1.1826 | 25.9 | 3490 | 2695 |
| parity | warm | `glm-ocr-json-invoice` | scan | 10/10 | 4.255 | 14.1 | 1.1391 | 0.0000 | 1.1826 | 25.9 | 3490 | 2695 |
| parity | warm | `glm-ocr-text` | degraded | 30/30 | 3.594 | 16.7 | 0.0000 | 1.0000 | 0.0000 | 16.9 | 3490 | 2553 |
| parity | warm | `glm-ocr-text` | digital | 30/30 | 3.573 | 16.8 | 0.0000 | 1.0000 | 0.0000 | 17.0 | 3490 | 2553 |
| parity | warm | `glm-ocr-text` | scan | 30/30 | 3.595 | 16.7 | 0.0000 | 1.0000 | 0.0000 | 16.9 | 3490 | 2553 |
