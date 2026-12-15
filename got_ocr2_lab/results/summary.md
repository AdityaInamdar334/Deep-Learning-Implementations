| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `got-ocr2-format` | dense_table | 6/6 | 6.201 | 9.7 | 0.7176 | 0.3000 | 0.7176 | 56.9 | 4284 | 1779 |
| hard | warm | `got-ocr2-format` | mixed_fineprint | 6/6 | 4.975 | 12.1 | 0.2945 | 0.4444 | 0.2945 | 55.7 | 4284 | 1779 |
| hard | warm | `got-ocr2-format` | noisy_receipt | 6/6 | 3.385 | 17.7 | 0.0334 | 1.0000 | 0.0334 | 54.3 | 4284 | 1779 |
| hard | warm | `got-ocr2-format` | two_column | 6/6 | 3.483 | 17.2 | 0.1345 | 0.2857 | 0.1345 | 53.3 | 4284 | 1779 |
| hard | warm | `got-ocr2-plain` | dense_table | 6/6 | 4.256 | 14.1 | 0.2539 | 1.0000 | 0.2539 | 54.8 | 4282 | 1968 |
| hard | warm | `got-ocr2-plain` | mixed_fineprint | 6/6 | 17.431 | 3.4 | 2.4370 | 0.7778 | 2.4370 | 57.1 | 4282 | 1968 |
| hard | warm | `got-ocr2-plain` | noisy_receipt | 6/6 | 3.570 | 16.8 | 0.0800 | 0.1429 | 0.0800 | 52.7 | 4282 | 1968 |
| hard | warm | `got-ocr2-plain` | two_column | 6/6 | 3.164 | 19.0 | 0.0000 | 1.0000 | 0.0000 | 52.5 | 4282 | 1968 |
| parity | cold | `got-ocr2-plain` | degraded | 10/10 | 8.910 | 6.7 | 0.2087 | 0.3333 | 0.2087 | 25.7 | 4264 | 1708 |
| parity | cold | `got-ocr2-plain` | digital | 10/10 | 9.033 | 6.6 | 0.5000 | 0.3333 | 0.5000 | 27.0 | 4278 | 1720 |
| parity | cold | `got-ocr2-plain` | scan | 10/10 | 9.025 | 6.6 | 0.5043 | 0.3333 | 0.5043 | 27.0 | 4278 | 1716 |
| parity | warm | `got-ocr2-plain` | degraded | 30/30 | 1.385 | 43.3 | 0.2087 | 0.3333 | 0.2087 | 39.4 | 4278 | 1812 |
| parity | warm | `got-ocr2-plain` | digital | 30/30 | 1.469 | 40.8 | 0.5000 | 0.3333 | 0.5000 | 40.9 | 4278 | 1812 |
| parity | warm | `got-ocr2-plain` | scan | 30/30 | 1.485 | 40.4 | 0.5043 | 0.3333 | 0.5043 | 40.3 | 4278 | 1812 |
