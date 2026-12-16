| Suite | Mode | Backend | Kind | OK | ParseOK | Med Blocks | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `dots-ocr-nf4-layout` | dense_table | 18/18 | 18/18 | 3.0 | 19.190 | 3.1 | 0.0000 | 1.0000 | 1.2623 | 27.8 | 3230 | 6674 |
| hard | warm | `dots-ocr-nf4-layout` | mixed_fineprint | 18/18 | 18/18 | 6.0 | 15.962 | 3.8 | 0.0203 | 1.0000 | 0.0304 | 26.2 | 3230 | 6674 |
| hard | warm | `dots-ocr-nf4-layout` | noisy_receipt | 18/18 | 18/18 | 13.0 | 19.062 | 3.1 | 0.0000 | 1.0000 | 0.0000 | 31.5 | 3230 | 6674 |
| hard | warm | `dots-ocr-nf4-layout` | two_column | 18/18 | 18/18 | 5.0 | 13.721 | 4.4 | 0.0000 | 1.0000 | 0.0000 | 24.7 | 3230 | 6674 |
| hard | warm | `dots-ocr-nf4-ocr` | dense_table | 18/18 | 18/18 | 1.0 | 16.064 | 3.7 | 0.1273 | 0.9000 | 1.2961 | 25.9 | 3226 | 6467 |
| hard | warm | `dots-ocr-nf4-ocr` | mixed_fineprint | 18/18 | 18/18 | 1.0 | 10.381 | 5.8 | 0.0246 | 1.0000 | 0.0347 | 21.0 | 3226 | 6467 |
| hard | warm | `dots-ocr-nf4-ocr` | noisy_receipt | 18/18 | 18/18 | 1.0 | 7.567 | 7.9 | 0.0000 | 1.0000 | 0.0000 | 23.9 | 3226 | 6467 |
| hard | warm | `dots-ocr-nf4-ocr` | two_column | 18/18 | 18/18 | 1.0 | 8.152 | 7.4 | 0.0789 | 0.8571 | 0.0789 | 16.6 | 3226 | 6467 |
| parity | cold | `dots-ocr-nf4-layout` | degraded | 10/10 | 10/10 | 2.0 | 20.353 | 2.9 | 0.0000 | 1.0000 | 1.9304 | 20.4 | 3168 | 6679 |
| parity | cold | `dots-ocr-nf4-layout` | digital | 10/10 | 10/10 | 2.0 | 20.504 | 2.9 | 0.0000 | 1.0000 | 1.9304 | 20.4 | 3168 | 6562 |
| parity | cold | `dots-ocr-nf4-layout` | scan | 10/10 | 10/10 | 3.0 | 21.070 | 2.8 | 0.0000 | 1.0000 | 1.5652 | 21.0 | 3168 | 6619 |
| parity | warm | `dots-ocr-nf4-layout` | degraded | 30/30 | 30/30 | 2.0 | 10.388 | 5.8 | 0.0000 | 1.0000 | 1.9304 | 20.7 | 3168 | 6750 |
| parity | warm | `dots-ocr-nf4-layout` | digital | 30/30 | 30/30 | 2.0 | 10.478 | 5.7 | 0.0000 | 1.0000 | 1.9304 | 20.5 | 3168 | 6750 |
| parity | warm | `dots-ocr-nf4-layout` | scan | 30/30 | 30/30 | 3.0 | 11.083 | 5.4 | 0.0000 | 1.0000 | 1.5652 | 21.0 | 3168 | 6750 |
