| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `deepseek-ocr2-nf4-free` | dense_table | 18/18 | 13.380 | 4.5 | 0.0026 | 1.0000 | 0.0648 | 21.2 | 4766 | 7373 |
| hard | warm | `deepseek-ocr2-nf4-free` | mixed_fineprint | 18/18 | 10.489 | 5.7 | 0.0398 | 0.8889 | 0.0456 | 20.5 | 4766 | 7373 |
| hard | warm | `deepseek-ocr2-nf4-free` | noisy_receipt | 18/18 | 7.954 | 7.5 | 0.0000 | 1.0000 | 0.0000 | 19.1 | 4766 | 7373 |
| hard | warm | `deepseek-ocr2-nf4-free` | two_column | 18/18 | 7.767 | 7.7 | 0.0000 | 1.0000 | 0.0000 | 19.4 | 4766 | 7373 |
| hard | warm | `deepseek-ocr2-nf4-md` | dense_table | 6/6 | 15.224 | 3.9 | 0.0000 | 1.0000 | 1.6286 | 21.2 | 4748 | 7344 |
| hard | warm | `deepseek-ocr2-nf4-md` | mixed_fineprint | 6/6 | 15.341 | 3.9 | 0.0391 | 0.8333 | 0.5282 | 21.0 | 4748 | 7344 |
| hard | warm | `deepseek-ocr2-nf4-md` | noisy_receipt | 6/6 | 18.198 | 3.3 | 0.0000 | 1.0000 | 2.4381 | 21.2 | 4748 | 7344 |
| hard | warm | `deepseek-ocr2-nf4-md` | two_column | 6/6 | 10.013 | 6.0 | 0.0789 | 0.8571 | 0.3289 | 20.2 | 4748 | 7344 |
| parity | cold | `deepseek-ocr2-nf4-free` | degraded | 10/10 | 17.291 | 3.5 | 0.0000 | 1.0000 | 0.0696 | 14.0 | 4766 | 7416 |
| parity | cold | `deepseek-ocr2-nf4-free` | digital | 10/10 | 17.240 | 3.5 | 0.0000 | 1.0000 | 0.0696 | 14.0 | 4766 | 7382 |
| parity | cold | `deepseek-ocr2-nf4-free` | scan | 10/10 | 17.241 | 3.5 | 0.0000 | 1.0000 | 0.0696 | 13.9 | 4766 | 7361 |
| parity | warm | `deepseek-ocr2-nf4-free` | degraded | 30/30 | 4.060 | 14.8 | 0.0000 | 1.0000 | 0.0696 | 16.0 | 4768 | 7370 |
| parity | warm | `deepseek-ocr2-nf4-free` | digital | 30/30 | 4.030 | 14.9 | 0.0000 | 1.0000 | 0.0696 | 16.1 | 4768 | 7370 |
| parity | warm | `deepseek-ocr2-nf4-free` | scan | 30/30 | 4.049 | 14.8 | 0.0000 | 1.0000 | 0.0696 | 16.1 | 4768 | 7370 |
