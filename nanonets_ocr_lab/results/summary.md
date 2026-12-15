| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `nanonets-ocr2-3b-nf4` | dense_table | 18/18 | 23.746 | 2.5 | 0.0000 | 1.0000 | 1.5792 | 24.4 | 3256 | 8193 |
| hard | warm | `nanonets-ocr2-3b-nf4` | mixed_fineprint | 18/18 | 9.937 | 6.0 | 0.0000 | 1.0000 | 0.0058 | 21.4 | 3256 | 8193 |
| hard | warm | `nanonets-ocr2-3b-nf4` | noisy_receipt | 18/18 | 13.875 | 4.3 | 0.0000 | 1.0000 | 0.8033 | 24.1 | 3256 | 8193 |
| hard | warm | `nanonets-ocr2-3b-nf4` | two_column | 18/18 | 8.438 | 7.1 | 0.0000 | 1.0000 | 0.0058 | 20.5 | 3256 | 8193 |
| parity | cold | `nanonets-ocr2-3b-nf4` | degraded | 10/10 | 22.829 | 2.6 | 0.0000 | 1.0000 | 1.9565 | 19.3 | 3202 | 7831 |
| parity | cold | `nanonets-ocr2-3b-nf4` | digital | 10/10 | 22.575 | 2.7 | 0.0000 | 1.0000 | 1.7118 | 19.0 | 3202 | 7838 |
| parity | cold | `nanonets-ocr2-3b-nf4` | scan | 10/10 | 22.927 | 2.6 | 0.0000 | 1.0000 | 1.9565 | 19.3 | 3202 | 7689 |
| parity | warm | `nanonets-ocr2-3b-nf4` | degraded | 30/30 | 9.562 | 6.3 | 0.0000 | 1.0000 | 1.9565 | 20.8 | 3202 | 7854 |
| parity | warm | `nanonets-ocr2-3b-nf4` | digital | 30/30 | 8.861 | 6.8 | 0.0000 | 1.0000 | 1.7118 | 20.5 | 3202 | 7854 |
| parity | warm | `nanonets-ocr2-3b-nf4` | scan | 30/30 | 9.561 | 6.3 | 0.0000 | 1.0000 | 1.9565 | 20.8 | 3202 | 7854 |
