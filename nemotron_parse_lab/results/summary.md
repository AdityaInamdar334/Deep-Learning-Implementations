| Suite | Mode | Backend | Kind | OK | ParseOK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `nemotron-3.5-parse` | dense_table | 18/18 | 18/18 | 3.950 | 15.2 | 0.0052 | 1.0000 | 1.2987 | 91.3 | 2032 | 4432 |
| hard | warm | `nemotron-3.5-parse` | mixed_fineprint | 18/18 | 18/18 | 3.508 | 17.1 | 0.0159 | 0.8889 | 0.0159 | 81.1 | 2032 | 4432 |
| hard | warm | `nemotron-3.5-parse` | noisy_receipt | 18/18 | 18/18 | 2.081 | 28.8 | 0.0067 | 1.0000 | 0.0067 | 132.6 | 2032 | 4432 |
| hard | warm | `nemotron-3.5-parse` | two_column | 18/18 | 18/18 | 3.025 | 19.8 | 0.0000 | 1.0000 | 0.0000 | 67.2 | 2032 | 4432 |
| parity | cold | `nemotron-3.5-parse` | degraded | 10/10 | 10/10 | 11.143 | 5.4 | 0.0000 | 1.0000 | 1.5391 | 39.2 | 2030 | 4453 |
| parity | cold | `nemotron-3.5-parse` | digital | 10/10 | 10/10 | 11.143 | 5.4 | 0.0000 | 1.0000 | 1.3043 | 37.3 | 2030 | 4431 |
| parity | cold | `nemotron-3.5-parse` | scan | 10/10 | 10/10 | 11.154 | 5.4 | 0.0000 | 1.0000 | 1.3043 | 37.5 | 2030 | 4431 |
| parity | warm | `nemotron-3.5-parse` | degraded | 30/30 | 30/30 | 2.513 | 23.9 | 0.0000 | 1.0000 | 1.5391 | 44.7 | 2030 | 4461 |
| parity | warm | `nemotron-3.5-parse` | digital | 30/30 | 30/30 | 2.465 | 24.3 | 0.0000 | 1.0000 | 1.3043 | 43.9 | 2030 | 4461 |
| parity | warm | `nemotron-3.5-parse` | scan | 30/30 | 30/30 | 2.485 | 24.1 | 0.0000 | 1.0000 | 1.3043 | 43.0 | 2030 | 4461 |
