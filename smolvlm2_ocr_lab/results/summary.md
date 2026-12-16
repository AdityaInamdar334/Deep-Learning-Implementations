| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `smolvlm2-2.2b-bf16` | dense_table | 18/18 | 5.825 | 10.3 | 0.0000 | 1.0000 | 0.0000 | 44.0 | 4956 | 8477 |
| hard | warm | `smolvlm2-2.2b-bf16` | mixed_fineprint | 18/18 | 5.031 | 11.9 | 0.2424 | 0.6111 | 0.2424 | 42.6 | 4956 | 8477 |
| hard | warm | `smolvlm2-2.2b-bf16` | noisy_receipt | 18/18 | 4.470 | 13.4 | 0.0017 | 0.9286 | 0.0017 | 45.4 | 4956 | 8477 |
| hard | warm | `smolvlm2-2.2b-bf16` | two_column | 18/18 | 4.546 | 13.2 | 0.3584 | 1.0000 | 0.3584 | 42.3 | 4956 | 8477 |
| parity | cold | `smolvlm2-2.2b-bf16` | degraded | 10/10 | 13.827 | 4.3 | 0.2348 | 0.8333 | 0.2957 | 23.5 | 4956 | 9338 |
| parity | cold | `smolvlm2-2.2b-bf16` | digital | 10/10 | 13.744 | 4.4 | 0.0000 | 1.0000 | 0.0000 | 21.3 | 4956 | 8615 |
| parity | cold | `smolvlm2-2.2b-bf16` | scan | 10/10 | 13.627 | 4.4 | 0.0000 | 1.0000 | 0.0000 | 21.4 | 4956 | 8491 |
| parity | warm | `smolvlm2-2.2b-bf16` | degraded | 30/30 | 2.337 | 25.7 | 0.2348 | 0.8333 | 0.2957 | 31.2 | 4956 | 8779 |
| parity | warm | `smolvlm2-2.2b-bf16` | digital | 30/30 | 2.184 | 27.5 | 0.0000 | 1.0000 | 0.0000 | 29.2 | 4956 | 8779 |
| parity | warm | `smolvlm2-2.2b-bf16` | scan | 30/30 | 2.145 | 28.0 | 0.0000 | 1.0000 | 0.0000 | 29.0 | 4956 | 8779 |
