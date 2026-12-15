| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `hunyuan-ocr-1.5-parse` | dense_table | 6/6 | 9.599 | 6.3 | 0.2296 | 0.9500 | 1.3400 | 40.0 | 2464 | 2645 |
| hard | warm | `hunyuan-ocr-1.5-parse` | mixed_fineprint | 6/6 | 7.239 | 8.3 | 0.7496 | 0.0000 | 0.7496 | 38.6 | 2464 | 2645 |
| hard | warm | `hunyuan-ocr-1.5-parse` | noisy_receipt | 6/6 | 4.121 | 14.6 | 0.0000 | 1.0000 | 0.0000 | 37.9 | 2464 | 2645 |
| hard | warm | `hunyuan-ocr-1.5-parse` | two_column | 6/6 | 3.880 | 15.5 | 0.0789 | 0.8571 | 0.0789 | 32.7 | 2464 | 2645 |
| hard | warm | `hunyuan-ocr-1.5-plain` | dense_table | 18/18 | 6.507 | 9.2 | 0.0000 | 1.0000 | 0.0623 | 38.9 | 2464 | 2555 |
| hard | warm | `hunyuan-ocr-1.5-plain` | mixed_fineprint | 18/18 | 5.725 | 10.5 | 0.0304 | 0.8889 | 0.0405 | 37.4 | 2464 | 2555 |
| hard | warm | `hunyuan-ocr-1.5-plain` | noisy_receipt | 18/18 | 3.986 | 15.1 | 0.0000 | 1.0000 | 0.0000 | 39.1 | 2464 | 2555 |
| hard | warm | `hunyuan-ocr-1.5-plain` | two_column | 18/18 | 4.357 | 13.8 | 0.0000 | 1.0000 | 0.0000 | 34.9 | 2464 | 2555 |
| parity | cold | `hunyuan-ocr-1.5-plain` | degraded | 10/10 | 9.648 | 6.2 | 0.0000 | 1.0000 | 0.1739 | 21.4 | 2464 | 2418 |
| parity | cold | `hunyuan-ocr-1.5-plain` | digital | 10/10 | 9.652 | 6.2 | 0.0000 | 1.0000 | 0.0696 | 21.3 | 2464 | 2379 |
| parity | cold | `hunyuan-ocr-1.5-plain` | scan | 10/10 | 9.650 | 6.2 | 0.0000 | 1.0000 | 0.0696 | 21.5 | 2464 | 2308 |
| parity | warm | `hunyuan-ocr-1.5-plain` | degraded | 30/30 | 2.375 | 25.3 | 0.0000 | 1.0000 | 0.1739 | 25.3 | 2464 | 2506 |
| parity | warm | `hunyuan-ocr-1.5-plain` | digital | 30/30 | 2.357 | 25.5 | 0.0000 | 1.0000 | 0.0696 | 25.4 | 2464 | 2506 |
| parity | warm | `hunyuan-ocr-1.5-plain` | scan | 30/30 | 2.377 | 25.2 | 0.0000 | 1.0000 | 0.0696 | 25.2 | 2464 | 2506 |
