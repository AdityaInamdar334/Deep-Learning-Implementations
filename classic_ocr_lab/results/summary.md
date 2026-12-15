| Suite | Mode | Backend | Kind | OK | Med Boxes | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `easyocr-gpu` | dense_table | 18/18 | 44.0 | 0.909 | 66.0 | 0.0169 | 1.0000 | 0.0169 | 2778 | 1477 |
| hard | warm | `easyocr-gpu` | mixed_fineprint | 18/18 | 22.0 | 0.935 | 64.2 | 0.0405 | 0.5556 | 0.0405 | 2778 | 1477 |
| hard | warm | `easyocr-gpu` | noisy_receipt | 18/18 | 30.5 | 0.475 | 126.4 | 0.0501 | 0.6429 | 0.0501 | 2778 | 1477 |
| hard | warm | `easyocr-gpu` | two_column | 18/18 | 19.0 | 0.922 | 65.1 | 0.6272 | 1.0000 | 0.6272 | 2778 | 1477 |
| hard | warm | `rapidocr-cpu` | dense_table | 18/18 | 44.0 | 1.448 | 41.4 | 0.0000 | 1.0000 | 0.0000 | 0 | 809 |
| hard | warm | `rapidocr-cpu` | mixed_fineprint | 18/18 | 10.0 | 1.486 | 40.4 | 0.0051 | 0.8889 | 0.0051 | 0 | 809 |
| hard | warm | `rapidocr-cpu` | noisy_receipt | 18/18 | 13.0 | 0.870 | 68.9 | 0.0000 | 1.0000 | 0.0000 | 0 | 809 |
| hard | warm | `rapidocr-cpu` | two_column | 18/18 | 17.0 | 1.483 | 40.5 | 0.6284 | 1.0000 | 0.6284 | 0 | 809 |
| parity | cold | `easyocr-gpu` | degraded | 10/10 | 12.0 | 6.045 | 9.9 | 0.0087 | 0.8333 | 0.0087 | 2778 | 1308 |
| parity | cold | `easyocr-gpu` | digital | 10/10 | 12.0 | 6.031 | 9.9 | 0.0000 | 1.0000 | 0.0000 | 2778 | 1308 |
| parity | cold | `easyocr-gpu` | scan | 10/10 | 12.0 | 6.042 | 9.9 | 0.0000 | 1.0000 | 0.0000 | 2778 | 1308 |
| parity | cold | `rapidocr-cpu` | degraded | 10/10 | 12.0 | 2.544 | 23.6 | 0.0087 | 0.8333 | 0.0087 | 0 | 485 |
| parity | cold | `rapidocr-cpu` | digital | 10/10 | 12.0 | 2.418 | 24.8 | 0.0000 | 1.0000 | 0.0000 | 0 | 503 |
| parity | cold | `rapidocr-cpu` | scan | 10/10 | 12.0 | 2.558 | 23.5 | 0.0000 | 1.0000 | 0.0000 | 0 | 504 |
| parity | warm | `easyocr-gpu` | degraded | 30/30 | 12.0 | 0.604 | 99.4 | 0.0087 | 0.8333 | 0.0087 | 2778 | 1455 |
| parity | warm | `easyocr-gpu` | digital | 30/30 | 12.0 | 0.594 | 101.0 | 0.0000 | 1.0000 | 0.0000 | 2778 | 1455 |
| parity | warm | `easyocr-gpu` | scan | 30/30 | 12.0 | 0.614 | 97.8 | 0.0000 | 1.0000 | 0.0000 | 2778 | 1455 |
| parity | warm | `rapidocr-cpu` | degraded | 30/30 | 12.0 | 1.094 | 54.8 | 0.0087 | 0.8333 | 0.0087 | 0 | 805 |
| parity | warm | `rapidocr-cpu` | digital | 30/30 | 12.0 | 1.094 | 54.8 | 0.0000 | 1.0000 | 0.0000 | 0 | 805 |
| parity | warm | `rapidocr-cpu` | scan | 30/30 | 12.0 | 1.109 | 54.1 | 0.0000 | 1.0000 | 0.0000 | 0 | 805 |
