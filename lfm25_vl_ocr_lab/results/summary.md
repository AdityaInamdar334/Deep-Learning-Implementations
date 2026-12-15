| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `lfm2.5-vl-3b-nf4` | dense_table | 18/18 | 7.948 | 7.5 | 0.0779 | 1.0000 | 0.0779 | 32.3 | 3022 | 6412 |
| hard | warm | `lfm2.5-vl-3b-nf4` | mixed_fineprint | 18/18 | 6.761 | 8.9 | 0.0043 | 0.7778 | 0.0043 | 31.4 | 3022 | 6412 |
| hard | warm | `lfm2.5-vl-3b-nf4` | noisy_receipt | 18/18 | 5.095 | 11.8 | 0.0000 | 1.0000 | 0.0000 | 30.0 | 3022 | 6412 |
| hard | warm | `lfm2.5-vl-3b-nf4` | two_column | 18/18 | 5.035 | 11.9 | 0.0000 | 1.0000 | 0.0000 | 29.8 | 3022 | 6412 |
| parity | cold | `lfm2.5-vl-3b-nf4` | degraded | 10/10 | 19.624 | 3.1 | 0.0000 | 1.0000 | 0.0696 | 17.6 | 3022 | 6441 |
| parity | cold | `lfm2.5-vl-3b-nf4` | digital | 10/10 | 20.593 | 2.9 | 0.0000 | 1.0000 | 0.6957 | 21.3 | 3022 | 6491 |
| parity | cold | `lfm2.5-vl-3b-nf4` | scan | 10/10 | 20.805 | 2.9 | 0.0000 | 1.0000 | 0.8348 | 22.5 | 3022 | 6550 |
| parity | warm | `lfm2.5-vl-3b-nf4` | degraded | 30/30 | 2.532 | 23.7 | 0.0000 | 1.0000 | 0.0696 | 22.5 | 3022 | 6493 |
| parity | warm | `lfm2.5-vl-3b-nf4` | digital | 30/30 | 3.376 | 17.8 | 0.0000 | 1.0000 | 0.6957 | 26.1 | 3022 | 6493 |
| parity | warm | `lfm2.5-vl-3b-nf4` | scan | 30/30 | 3.685 | 16.3 | 0.0000 | 1.0000 | 0.8348 | 26.9 | 3022 | 6493 |
