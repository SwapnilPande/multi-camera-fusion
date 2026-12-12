Single-view depth vs OAK sensor depth, clip `n19`, every 5th frame (10 frames x 2 OAKs), max depth 5 m. Mean over images. raw = metric output; med = per-image median scale; lsq = per-image least-squares scale+shift. mapanything+5%: sensor depth on a random 5% of pixels fed in, scored on the other 95%. s = median(ref/pred) (1 = correct metric scale). Time = median s/img (excl. model load), VRAM = peak torch allocation.

| model | cam | raw AbsRel | raw δ1 | raw MAE m | s | med AbsRel | med δ1 | lsq AbsRel | lsq δ1 | s/img | VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| da3-metric | scene_camera | 0.206 | 0.739 | 0.190 | 0.90 | 0.131 | 0.870 | 0.156 | 0.872 | 0.04 | 1.4 |
| da3-metric | wrist_camera | 0.186 | 0.754 | 0.161 | 0.89 | 0.122 | 0.846 | 0.158 | 0.803 | 0.04 | 1.4 |
| da3-metric | all | 0.196 | 0.746 | 0.175 | 0.90 | 0.126 | 0.858 | 0.157 | 0.837 | 0.04 | 1.4 |
| da3-nested | scene_camera | 0.213 | 0.698 | 0.208 | 0.91 | 0.145 | 0.814 | 0.182 | 0.809 | 0.14 | 6.7 |
| da3-nested | wrist_camera | 0.258 | 0.548 | 0.210 | 0.84 | 0.167 | 0.708 | 0.185 | 0.758 | 0.14 | 6.7 |
| da3-nested | all | 0.235 | 0.623 | 0.209 | 0.90 | 0.156 | 0.761 | 0.183 | 0.784 | 0.14 | 6.7 |
| unik3d | scene_camera | 0.616 | 0.083 | 0.512 | 0.64 | 0.121 | 0.874 | 0.161 | 0.823 | 0.09 | 2.6 |
| unik3d | wrist_camera | 0.377 | 0.370 | 0.264 | 0.72 | 0.122 | 0.829 | 0.138 | 0.860 | 0.09 | 2.6 |
| unik3d | all | 0.497 | 0.226 | 0.388 | 0.67 | 0.121 | 0.851 | 0.149 | 0.842 | 0.09 | 2.6 |
| moge | scene_camera | 0.439 | 0.244 | 0.373 | 0.69 | 0.140 | 0.830 | 0.186 | 0.775 | 0.64 | 2.7 |
| moge | wrist_camera | 0.232 | 0.623 | 0.224 | 0.84 | 0.130 | 0.813 | 0.223 | 0.659 | 0.64 | 2.7 |
| moge | all | 0.336 | 0.433 | 0.298 | 0.78 | 0.135 | 0.822 | 0.204 | 0.717 | 0.64 | 2.7 |
| mapanything | scene_camera | 1.052 | 0.032 | 0.844 | 0.56 | 0.124 | 0.854 | 0.163 | 0.862 | 0.10 | 5.0 |
| mapanything | wrist_camera | 0.905 | 0.025 | 0.696 | 0.52 | 0.135 | 0.793 | 0.159 | 0.800 | 0.10 | 5.0 |
| mapanything | all | 0.978 | 0.029 | 0.770 | 0.53 | 0.129 | 0.823 | 0.161 | 0.831 | 0.10 | 5.0 |
| mapanything+5% | scene_camera | 0.066 | 0.957 | 0.068 | 1.01 | 0.064 | 0.957 | 0.086 | 0.948 | 0.10 | 5.0 |
| mapanything+5% | wrist_camera | 0.052 | 0.962 | 0.047 | 1.00 | 0.049 | 0.962 | 0.055 | 0.962 | 0.10 | 5.0 |
| mapanything+5% | all | 0.059 | 0.959 | 0.057 | 1.01 | 0.057 | 0.959 | 0.071 | 0.955 | 0.10 | 5.0 |
