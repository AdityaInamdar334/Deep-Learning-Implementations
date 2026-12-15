| Suite | Mode | Backend | Kind | OK | Med Sec | Pages/Min | Clean CER | Clean Recall | Raw CER | Tok/s | Peak VRAM (MiB) | Peak RSS (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard | warm | `qwen3-vl-4b-nf4` | dense_table | 18/18 | 15.786 | 3.8 | 0.0000 | 1.0000 | 0.1608 | 20.2 | 3672 | 9028 |
| hard | warm | `qwen3-vl-4b-nf4` | mixed_fineprint | 18/18 | 10.770 | 5.6 | 0.0000 | 1.0000 | 0.0101 | 19.5 | 3672 | 9028 |
| hard | warm | `qwen3-vl-4b-nf4` | noisy_receipt | 18/18 | 8.980 | 6.7 | 0.0000 | 1.0000 | 0.0000 | 20.3 | 3672 | 9028 |
| hard | warm | `qwen3-vl-4b-nf4` | two_column | 18/18 | 8.680 | 6.9 | 0.0000 | 1.0000 | 0.0000 | 18.6 | 3672 | 9028 |
| parity | cold | `qwen3-vl-4b-nf4` | degraded | 10/10 | 18.753 | 3.2 | 0.0000 | 1.0000 | 0.1652 | 13.4 | 3672 | 9050 |
| parity | cold | `qwen3-vl-4b-nf4` | digital | 10/10 | 18.680 | 3.2 | 0.0000 | 1.0000 | 0.1652 | 13.3 | 3672 | 9036 |
| parity | cold | `qwen3-vl-4b-nf4` | scan | 10/10 | 18.603 | 3.2 | 0.0000 | 1.0000 | 0.1652 | 13.3 | 3672 | 9121 |
| parity | warm | `qwen3-vl-4b-nf4` | degraded | 30/30 | 4.945 | 12.1 | 0.0000 | 1.0000 | 0.1652 | 15.5 | 3672 | 9194 |
| parity | warm | `qwen3-vl-4b-nf4` | digital | 30/30 | 4.863 | 12.3 | 0.0000 | 1.0000 | 0.1652 | 15.4 | 3672 | 9194 |
| parity | warm | `qwen3-vl-4b-nf4` | scan | 30/30 | 4.903 | 12.2 | 0.0000 | 1.0000 | 0.1652 | 15.3 | 3672 | 9194 |
