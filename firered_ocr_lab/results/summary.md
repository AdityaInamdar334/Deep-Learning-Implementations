| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `firered-ocr-2b` | dense_table | 18/18 | 12.330 | 4.9 | 0.0000 | 1.0000 | 1.1844 | 34.5 | 4796 | 4122 |
| hard | warm | `firered-ocr-2b` | mixed_fineprint | 18/18 | 6.627 | 9.1 | 0.0000 | 1.0000 | 0.0000 | 31.1 | 4796 | 4122 |
| hard | warm | `firered-ocr-2b` | noisy_receipt | 18/18 | 5.505 | 10.9 | 0.0000 | 1.0000 | 0.0000 | 33.0 | 4796 | 4122 |
| hard | warm | `firered-ocr-2b` | two_column | 18/18 | 4.673 | 12.8 | 0.0789 | 0.8571 | 0.0789 | 29.0 | 4796 | 4122 |
| parity | cold | `firered-ocr-2b` | degraded | 10/10 | 12.868 | 4.7 | 0.0000 | 1.0000 | 1.5391 | 26.2 | 4796 | 4321 |
| parity | cold | `firered-ocr-2b` | digital | 10/10 | 12.602 | 4.8 | 0.0000 | 1.0000 | 1.3043 | 25.3 | 4796 | 4483 |
| parity | cold | `firered-ocr-2b` | scan | 10/10 | 12.533 | 4.8 | 0.0000 | 1.0000 | 1.3043 | 25.3 | 4796 | 4437 |
| parity | warm | `firered-ocr-2b` | degraded | 30/30 | 4.709 | 12.7 | 0.0000 | 1.0000 | 1.5391 | 28.6 | 4796 | 4304 |
| parity | warm | `firered-ocr-2b` | digital | 30/30 | 4.313 | 13.9 | 0.0000 | 1.0000 | 1.3043 | 28.4 | 4796 | 4304 |
| parity | warm | `firered-ocr-2b` | scan | 30/30 | 4.381 | 13.7 | 0.0000 | 1.0000 | 1.3043 | 28.1 | 4796 | 4304 |
