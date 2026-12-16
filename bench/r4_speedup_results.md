# Milestone 4 ACE-Step Speedup Benchmark

- **Timestamp**: `2026-12-16T15:58:13Z`
- **Model**: `acestep-v15-turbo` (MLX DiT + MLX VAE, `init_llm=False`)

| Mode | Target (s) | Gen Time (s) | RTF | Text Cond (s) | VAE Decode (s) | VAE Chunk | Peak Mem (GB) | MLX Peak (GB) | Backend |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| baseline | 30 | 37.46 | 1.249 | 0.074 | 6.04 | 512 | 11.32 | 11.32 | mlx |
| baseline | 60 | 47.15 | 0.786 | 0.079 | 7.21 | 512 | 12.02 | 12.02 | mlx |
| optimized | 30 | 36.77 | 1.226 | 0.060 | 5.16 | 800 | 14.57 | 14.57 | mlx |
| optimized | 60 | 54.69 | 0.911 | 0.082 | 7.96 | 800 | 15.11 | 15.11 | mlx |

## Before vs After Summary

- **30s**: RTF `1.249` -> `1.226` (`1.02x`), total saved `0.69s` (VAE saved `0.88s`, text cond saved `0.015s`)
- **60s**: RTF `0.786` -> `0.911` (`0.86x`), total saved `-7.53s` (VAE saved `-0.74s`, text cond saved `-0.003s`)
