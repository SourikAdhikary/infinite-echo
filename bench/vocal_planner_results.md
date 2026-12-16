# Lyrical Vocal Planner Mode Benchmark

- **Timestamp**: `2026-12-16T15:04:45Z`
- **Checkpoints**: turbo=`True`, 5Hz-lm-1.7B=`True`, base=`False`
- **Gate Rule**: `PLANNER_MODE_LYRICAL_DEFAULT = True iff 90s Planner Mode has clean vocals and RTF < 0.8`
- **Recommended `PLANNER_MODE_LYRICAL_DEFAULT`**: `False`

| Mode | Target (s) | Actual (s) | Gen Time (s) | RTF | Peak Mem (GB) | MLX Peak (GB) | Backend | Vocal Band (dB) | Ratio (dB) | ZCR | Centroid (Hz) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| dit_only | 60 | 60.0 | 37.40 | 0.623 | 12.02 | 12.02 | mlx | -57.5 | 7.8 | 0.0531 | 1552 |
| dit_only | 90 | 90.0 | 55.36 | 0.615 | 12.03 | 12.03 | mlx | -55.5 | 8.1 | 0.0488 | 1560 |
| planner_llm | 60 | 60.0 | 107.91 | 1.799 | 15.47 | 15.47 | mlx | -40.7 | 14.3 | 0.0331 | 1494 |
| planner_llm | 90 | 90.0 | 127.07 | 1.412 | 15.49 | 15.49 | mlx | -39.4 | 12.8 | 0.0667 | 1905 |
