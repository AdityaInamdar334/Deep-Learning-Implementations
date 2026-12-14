| Suite | Mode | Backend | Kind | OK | ParseOK | FineRoute | Med Sec | Pages/Min | Clean CER | Clean Recall | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `granite-258m` | dense_table | 6/6 | 6/6 | N/A | 9.685 | 6.2 | 0.0000 | 1.0000 | 28.3 | 1234 | 2017 |
| hard | warm | `granite-258m` | mixed_fineprint | 6/6 | 6/6 | N/A | 9.103 | 6.6 | 0.3936 | 0.5556 | 28.6 | 1234 | 2017 |
| hard | warm | `granite-258m` | noisy_receipt | 6/6 | 6/6 | N/A | 11.651 | 5.1 | 0.1200 | 1.0000 | 33.8 | 1234 | 2017 |
| hard | warm | `granite-258m` | two_column | 6/6 | 6/6 | N/A | 8.350 | 7.2 | 0.0000 | 1.0000 | 28.6 | 1234 | 2017 |
| hard | warm | `granite-v2-500m` | dense_table | 18/18 | 18/18 | 0/18 | 5.280 | 11.4 | 0.0000 | 1.0000 | 44.3 | 1672 | 2126 |
| hard | warm | `granite-v2-500m` | mixed_fineprint | 18/18 | 18/18 | 0/18 | 5.703 | 10.5 | 0.0072 | 0.8889 | 44.6 | 1672 | 2126 |
| hard | warm | `granite-v2-500m` | noisy_receipt | 18/18 | 18/18 | 0/18 | 4.560 | 13.2 | 0.0000 | 1.0000 | 46.2 | 1672 | 2126 |
| hard | warm | `granite-v2-500m` | two_column | 18/18 | 18/18 | 0/18 | 3.973 | 15.1 | 0.0000 | 1.0000 | 42.5 | 1672 | 2126 |
| parity | cold | `granite-v2-500m` | degraded | 10/10 | 10/10 | 0/10 | 11.234 | 5.3 | 0.1217 | 1.0000 | 29.8 | 1668 | 1980 |
| parity | cold | `granite-v2-500m` | digital | 10/10 | 10/10 | 0/10 | 11.140 | 5.4 | 0.0000 | 1.0000 | 28.1 | 1668 | 1980 |
| parity | cold | `granite-v2-500m` | scan | 10/10 | 10/10 | 0/10 | 11.102 | 5.4 | 0.0000 | 1.0000 | 28.0 | 1668 | 1980 |
| parity | warm | `granite-258m` | degraded | 10/10 | 10/10 | N/A | 9.584 | 6.3 | 0.5000 | 0.3333 | 28.5 | 1230 | 2011 |
| parity | warm | `granite-258m` | digital | 10/10 | 10/10 | N/A | 3.791 | 15.8 | 0.0000 | 1.0000 | 28.5 | 1230 | 2011 |
| parity | warm | `granite-258m` | scan | 10/10 | 10/10 | N/A | 2.981 | 20.1 | 0.2348 | 0.8333 | 27.6 | 1230 | 2011 |
| parity | warm | `granite-v2-500m` | degraded | 30/30 | 30/30 | 0/30 | 2.065 | 29.1 | 0.1217 | 1.0000 | 36.3 | 1668 | 2127 |
| parity | warm | `granite-v2-500m` | digital | 30/30 | 30/30 | 0/30 | 1.872 | 32.0 | 0.0000 | 1.0000 | 35.6 | 1668 | 2127 |
| parity | warm | `granite-v2-500m` | scan | 30/30 | 30/30 | 0/30 | 1.880 | 31.9 | 0.0000 | 1.0000 | 35.3 | 1668 | 2127 |
