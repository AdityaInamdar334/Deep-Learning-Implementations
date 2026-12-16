| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `internvl3.5-2b-bf16` | dense_table | 18/18 | 10.442 | 5.7 | 0.0000 | 1.0000 | 0.1837 | 31.5 | 5308 | 5066 |
| hard | warm | `internvl3.5-2b-bf16` | mixed_fineprint | 18/18 | 7.462 | 8.0 | 0.0072 | 0.8889 | 0.0232 | 29.3 | 5308 | 5066 |
| hard | warm | `internvl3.5-2b-bf16` | noisy_receipt | 18/18 | 5.873 | 10.2 | 0.0000 | 1.0000 | 0.0300 | 31.7 | 5308 | 5066 |
| hard | warm | `internvl3.5-2b-bf16` | two_column | 18/18 | 5.649 | 10.6 | 0.0000 | 1.0000 | 0.0132 | 28.2 | 5308 | 5066 |
| parity | cold | `internvl3.5-2b-bf16` | degraded | 10/10 | 14.497 | 4.1 | 0.0000 | 1.0000 | 0.0783 | 18.2 | 5306 | 4676 |
| parity | cold | `internvl3.5-2b-bf16` | digital | 10/10 | 14.659 | 4.1 | 0.0000 | 1.0000 | 0.0783 | 18.0 | 5306 | 4994 |
| parity | cold | `internvl3.5-2b-bf16` | scan | 10/10 | 14.560 | 4.1 | 0.0000 | 1.0000 | 0.0783 | 18.1 | 5306 | 4887 |
| parity | warm | `internvl3.5-2b-bf16` | degraded | 30/30 | 3.101 | 19.4 | 0.0000 | 1.0000 | 0.0783 | 22.2 | 5306 | 4735 |
| parity | warm | `internvl3.5-2b-bf16` | digital | 30/30 | 3.103 | 19.3 | 0.0000 | 1.0000 | 0.0783 | 21.9 | 5306 | 4735 |
| parity | warm | `internvl3.5-2b-bf16` | scan | 30/30 | 3.086 | 19.4 | 0.0000 | 1.0000 | 0.0783 | 22.0 | 5306 | 4735 |
