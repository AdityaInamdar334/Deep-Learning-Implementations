| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | cold | `ocria` | dense_table | 18/18 | 1.912 | 31.4 | 0.0000 | 1.0000 | 0.0623 | N/A | N/A | 527 |
| hard | cold | `ocria` | mixed_fineprint | 18/18 | 1.273 | 47.1 | 0.0101 | 0.7778 | 0.0101 | N/A | N/A | 335 |
| hard | cold | `ocria` | noisy_receipt | 18/18 | 1.116 | 53.7 | 0.0167 | 0.5714 | 0.0167 | N/A | N/A | 288 |
| hard | cold | `ocria` | two_column | 18/18 | 1.272 | 47.2 | 0.0015 | 0.8571 | 0.0015 | N/A | N/A | 326 |
| hard | warm | `lighton-3-1b` | dense_table | 18/18 | 16.273 | 3.7 | 0.0000 | 1.0000 | 1.5792 | 35.7 | 2722 | 2613 |
| hard | warm | `lighton-3-1b` | mixed_fineprint | 18/18 | 7.529 | 8.0 | 0.0601 | 0.7778 | 0.0760 | 31.4 | 2722 | 2613 |
| hard | warm | `lighton-3-1b` | noisy_receipt | 18/18 | 11.612 | 5.2 | 0.0000 | 1.0000 | 1.1993 | 35.2 | 2722 | 2613 |
| hard | warm | `lighton-3-1b` | two_column | 18/18 | 5.510 | 10.9 | 0.0000 | 1.0000 | 0.0000 | 28.3 | 2722 | 2613 |
| hard | warm | `lighton-3-1b-grounding` | dense_table | 6/6 | 17.636 | 3.4 | 0.0831 | 1.0000 | 1.5818 | 35.1 | 2720 | 2677 |
| hard | warm | `lighton-3-1b-grounding` | mixed_fineprint | 6/6 | 10.000 | 6.0 | 0.0420 | 0.8889 | 0.2504 | 32.7 | 2720 | 2677 |
| hard | warm | `lighton-3-1b-grounding` | noisy_receipt | 6/6 | 12.031 | 5.0 | 0.0233 | 1.0000 | 1.0750 | 34.7 | 2720 | 2677 |
| hard | warm | `lighton-3-1b-grounding` | two_column | 6/6 | 11.016 | 5.4 | 0.0044 | 1.0000 | 0.3962 | 32.1 | 2720 | 2677 |
| hard | warm | `paddle` | dense_table | 18/18 | 11.093 | 5.4 | 0.0000 | 1.0000 | 6.7818 | N/A | 4004 | 7774 |
| hard | warm | `paddle` | mixed_fineprint | 18/18 | 9.547 | 6.3 | 0.3792 | 0.6667 | 0.3792 | N/A | 4004 | 7774 |
| hard | warm | `paddle` | noisy_receipt | 18/18 | 9.582 | 6.3 | 0.0000 | 1.0000 | 0.0000 | N/A | 4004 | 7774 |
| hard | warm | `paddle` | two_column | 18/18 | 7.310 | 8.2 | 0.0000 | 1.0000 | 0.0000 | N/A | 4004 | 7774 |
| parity | cold | `lighton-3-1b` | degraded | 10/10 | 14.182 | 4.2 | 0.0000 | 1.0000 | 1.9565 | 28.4 | 2730 | 2520 |
| parity | cold | `lighton-3-1b` | digital | 10/10 | 14.127 | 4.2 | 0.0000 | 1.0000 | 1.9565 | 28.5 | 2720 | 2523 |
| parity | cold | `lighton-3-1b` | scan | 10/10 | 14.193 | 4.2 | 0.0000 | 1.0000 | 1.9565 | 28.5 | 2720 | 2614 |
| parity | warm | `lighton-3-1b` | degraded | 30/30 | 6.627 | 9.1 | 0.0000 | 1.0000 | 1.9565 | 30.2 | 3064 | 2504 |
| parity | warm | `lighton-3-1b` | digital | 30/30 | 6.577 | 9.1 | 0.0000 | 1.0000 | 1.9565 | 30.4 | 3064 | 2504 |
| parity | warm | `lighton-3-1b` | scan | 30/30 | 6.614 | 9.1 | 0.0000 | 1.0000 | 1.9565 | 30.2 | 3064 | 2504 |
| parity | warm | `paddle` | degraded | 30/30 | 3.373 | 17.8 | 0.0000 | 1.0000 | 6.4696 | N/A | 4112 | 7891 |
| parity | warm | `paddle` | digital | 30/30 | 3.345 | 17.9 | 0.0000 | 1.0000 | 6.4696 | N/A | 4112 | 7891 |
| parity | warm | `paddle` | scan | 30/30 | 3.351 | 17.9 | 0.0000 | 1.0000 | 6.4696 | N/A | 4112 | 7891 |
