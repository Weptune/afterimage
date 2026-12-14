## Information access readers (test accuracy %, mean and three reader seeds)


**trained**

| Reader | safe_bay | lamp | fault_bay | recorder_color | final_left_color |
|---|---:|---:|---:|---:|---:|
| summary | 50.0 (50.0, 50.0, 50.0) | 98.3 (98.4, 98.2, 98.3) | 51.0 (51.7, 51.0, 50.3) | 49.0 (48.4, 49.5, 49.1) | 87.3 (87.5, 88.3, 86.2) |
| history | 50.0 (50.0, 50.0, 50.0) | 100.0 (100.0, 100.0, 100.0) | 100.0 (100.0, 100.0, 100.0) | 95.7 (97.9, 96.4, 92.7) | 81.7 (82.0, 83.3, 79.8) |
| marked | 50.0 (50.0, 50.0, 50.0) | 100.0 (100.0, 100.0, 100.0) | 100.0 (100.0, 100.0, 100.0) | 95.7 (95.3, 96.9, 94.9) | 80.9 (83.1, 81.9, 77.9) |
| aligned | 84.8 (85.3, 84.2, 84.9) | 65.8 (66.7, 67.1, 63.8) | 100.0 (100.0, 100.0, 100.0) | 99.0 (99.0, 99.0, 99.0) | 90.1 (90.1, 90.4, 89.8) |

Hand rule applied to three aligned component readers: 93.5, 93.5, 93.2

Safe-bay accuracy against number of training layouts (16 episodes each):

| Layouts | history | aligned |
|---:|---:|---:|
| 12 | 50.0 | 69.6 |
| 24 | 50.0 | 79.3 |
| 48 | 50.0 | 87.8 |
| 96 | 50.0 | 84.8 |

**trained_prefix_removed**

| Reader | safe_bay | lamp | fault_bay | recorder_color | final_left_color |
|---|---:|---:|---:|---:|---:|
| summary | 50.0 (50.0, 50.0, 50.0) | 50.0 (50.0, 50.0, 50.0) | 50.0 (50.0, 50.0, 50.0) | 82.5 (82.3, 82.8, 82.3) | 86.3 (85.4, 87.5, 85.9) |
| history | 50.0 (50.0, 50.0, 50.0) | 50.0 (50.0, 50.0, 50.0) | 50.0 (50.0, 50.0, 50.0) | 98.6 (100.0, 97.9, 97.9) | 87.2 (83.9, 89.1, 88.5) |
| marked | 50.0 (50.0, 50.0, 50.0) | 50.0 (50.0, 50.0, 50.0) | 50.0 (50.0, 50.0, 50.0) | 100.0 (100.0, 100.0, 100.0) | 88.5 (85.9, 90.1, 89.6) |
| aligned | 50.0 (50.0, 50.0, 50.0) | 50.0 (50.0, 50.0, 50.0) | 50.0 (50.0, 50.0, 50.0) | 98.8 (97.9, 99.0, 99.5) | 82.6 (84.4, 82.8, 80.7) |

Hand rule applied to three aligned component readers: 50.0, 50.0, 50.0

**random_0**

| Reader | safe_bay | lamp | fault_bay | recorder_color | final_left_color |
|---|---:|---:|---:|---:|---:|
| summary | 50.0 (50.0, 50.0, 50.0) | 99.7 (100.0, 99.2, 100.0) | 50.2 (50.0, 50.5, 50.0) | 47.0 (49.6, 48.2, 43.4) | 33.8 (35.8, 33.6, 31.9) |
| history | 50.0 (50.0, 50.0, 50.0) | 100.0 (100.0, 100.0, 100.0) | 50.0 (50.0, 50.0, 50.0) | 29.7 (28.1, 29.0, 32.0) | 27.8 (28.1, 27.1, 28.1) |
| marked | 50.0 (50.0, 50.0, 50.0) | 100.0 (100.0, 100.0, 100.0) | 50.0 (50.0, 50.0, 50.0) | 29.6 (28.4, 30.2, 30.2) | 27.8 (28.1, 28.1, 27.1) |
| aligned | 50.0 (50.0, 49.9, 50.0) | 99.3 (100.0, 98.4, 99.3) | 56.9 (55.5, 59.5, 55.6) | 42.7 (45.2, 40.8, 42.2) | 34.9 (32.2, 38.8, 33.7) |

Hand rule applied to three aligned component readers: 50.4, 50.4, 50.0

**random_1**

| Reader | safe_bay | lamp | fault_bay | recorder_color | final_left_color |
|---|---:|---:|---:|---:|---:|
| summary | 50.0 (50.0, 50.0, 50.0) | 97.9 (97.9, 97.9, 97.9) | 50.7 (50.4, 50.8, 50.8) | 45.3 (49.3, 45.2, 41.3) | 36.0 (36.1, 34.8, 37.2) |
| history | 50.0 (50.0, 50.0, 50.0) | 99.0 (100.0, 100.0, 96.9) | 50.0 (50.0, 50.0, 50.0) | 30.0 (29.2, 31.2, 29.7) | 30.0 (30.2, 30.7, 29.2) |
| marked | 50.0 (50.0, 50.0, 50.0) | 98.5 (97.4, 98.2, 100.0) | 50.0 (50.0, 50.0, 50.0) | 29.5 (27.1, 30.2, 31.2) | 30.9 (31.2, 31.2, 30.1) |
| aligned | 50.1 (50.0, 50.1, 50.1) | 97.7 (97.7, 97.7, 97.9) | 52.8 (53.6, 53.1, 51.6) | 53.8 (58.6, 53.4, 49.3) | 36.6 (36.3, 39.3, 34.2) |

Hand rule applied to three aligned component readers: 50.4, 50.3, 49.5

**random_2**

| Reader | safe_bay | lamp | fault_bay | recorder_color | final_left_color |
|---|---:|---:|---:|---:|---:|
| summary | 49.9 (50.0, 50.0, 49.7) | 99.6 (100.0, 100.0, 98.7) | 62.1 (61.8, 62.1, 62.2) | 54.9 (58.1, 56.2, 50.5) | 41.5 (42.8, 34.6, 47.0) |
| history | 50.0 (50.0, 50.0, 50.1) | 98.9 (96.7, 100.0, 100.0) | 50.0 (50.0, 50.0, 50.0) | 28.5 (26.0, 30.2, 29.2) | 28.5 (28.1, 29.3, 28.1) |
| marked | 50.0 (50.0, 50.0, 50.0) | 99.3 (100.0, 100.0, 97.9) | 50.0 (50.0, 50.0, 50.0) | 28.1 (26.0, 28.1, 30.2) | 27.8 (28.1, 28.1, 27.1) |
| aligned | 50.0 (50.0, 50.0, 50.0) | 96.3 (95.7, 95.8, 97.4) | 67.8 (66.1, 73.3, 63.9) | 53.8 (58.2, 54.6, 48.7) | 50.7 (47.0, 54.7, 50.4) |

Hand rule applied to three aligned component readers: 52.1, 51.3, 50.7

Reader sanity check, XOR of two bits among 30 noise dimensions: test 100.0

## Retrieval versus composition (trained backbone)

| Reader | Safe bay, test (3 reader seeds) | Train |
|---|---:|---:|
| history reader, safe-bay label only, 3,000 updates | 50.0 (50.0, 50.0, 50.0) | 50.0 |
| history reader, safe-bay label only, 30,000 updates | 50.0 (50.0, 50.0, 50.0) | 50.0 |
| history reader, safe bay + fault + recorder + left colour labels | 49.8 (49.6, 49.7, 50.0) | 50.1 |
| MLP on the three correct latents (privileged timing) | 93.9 (94.7, 93.5, 93.5) | 99.4 |
| MLP on true one-hot components | 100.0 (100.0, 100.0, 100.0) | 100.0 |
| MLP on true one-hot components + 200 noise dimensions | 48.3 (47.3, 48.7, 48.8) | 100.0 |

## Decision audit

| Scoring variant | Correct | Chose left |
|---|---:|---:|
| quantized | 50.0 | 100.0 |
| float | 50.0 | 100.0 |
| true | 100.0 | 50.0 |
| same_left | 50.0 | 0.0 |
| reveal | 50.0 | 0.0 |
| mean | 50.0 | 41.7 |
| mirrored | 50.0 | 100.0 |
| swapped | 50.0 | 100.0 |
| calibrated | 50.0 | 100.0 |

## Supervised RGB sequence classifiers (768 development episodes each)

| Run | Safe choice | All four cases right | Fixed-early pairs reversed | Fixed-late pairs reversed | Lamp | Wall time |
|---|---:|---:|---:|---:|---:|---:|
| classifier-aux-s1729 | 100.0 | 192/192 | 384/384 | 384/384 | 100.0 | 8 min |
| classifier-aux-s1730 | 100.0 | 192/192 | 384/384 | 384/384 | 100.0 | 8 min |
| classifier-aux-s1731 | 100.0 | 192/192 | 384/384 | 384/384 | 100.0 | 8 min |
| classifier-final_left-s1729 | 100.0 | 192/192 | 384/384 | 384/384 | 100.0 | 10 min |
| classifier-nofault-components-s1729 | 100.0 | 192/192 | 384/384 | 384/384 | 100.0 | 6 min |
| classifier-nofault-recorder-s1729 | 50.0 | 0/192 | 90/384 | 0/384 | 100.0 | 6 min |
| classifier-recall-s1729 | 50.0 | 0/192 | 0/384 | 168/384 | 100.0 | 7 min |
| classifier-recorder-s1729 | 100.0 | 192/192 | 384/384 | 384/384 | 100.0 | 9 min |
| classifier-s1729 | 50.0 | 0/192 | 0/384 | 0/384 | 100.0 | 5 min |
| classifier-s1730 | 50.0 | 0/192 | 0/384 | 0/384 | 100.0 | 5 min |
| classifier-s1731 | 50.0 | 0/192 | 0/384 | 0/384 | 100.0 | 8 min |

## Single-frame facts from trained and random networks (same features, two probes)

| Network | fault/ridge | fault/mlp | recorder/ridge | recorder/mlp | left_colour/ridge | left_colour/mlp |
|---|---:|---:|---:|---:|---:|---:|
| review_random_seed1729 | 100.0 | 100.0 | 97.4 | 81.2 | 96.0 | 89.7 |
| access_random_0 | 95.8 | 69.8 | 60.9 | 36.7 | 73.0 | 51.3 |
| access_random_1 | 79.7 | 56.2 | 78.6 | 51.0 | 51.7 | 41.1 |
| access_random_2 | 95.8 | 72.9 | 85.2 | 55.2 | 75.8 | 65.1 |
| trained | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 93.8 |

## Jointly supervised history readers (test, final checkpoint)

| Reader | safe | fault | recorder | left colour |
|---|---:|---:|---:|---:|
| jointly supervised history reader, content | 50.0 | 50.4 | 80.7 | 71.7 |
| jointly supervised history reader, marked | 50.0 | 50.0 | 69.8 | 55.1 |

## Interventions: percentage of safe-bay answers that flip

| Model | Factor | n | input | stored_l0 | span_l0 | final_l0 | stored_l1 | lamp answer flips (input) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| classifier-aux-s1729 | fault | 768 | 100.0 | 16.1 | 69.5 | 30.5 | 0.0 | 0.0 |
| classifier-aux-s1729 | recorder | 768 | 100.0 | 25.4 | 22.4 | 77.6 | 0.0 | 0.0 |
| classifier-aux-s1729 | both | 768 | 0.0 | 35.9 | 41.8 | 41.8 | 0.0 | 0.0 |
| classifier-aux-s1729 | lamp | 768 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| classifier-aux-s1729 | sham | 768 | 0.0 | 0.0 | 12.0 | 12.1 | 0.0 | 0.0 |
| classifier-aux-s1730 | fault | 768 | 100.0 | 28.6 | 60.0 | 40.0 | 0.0 | 0.0 |
| classifier-aux-s1730 | recorder | 768 | 100.0 | 63.5 | 61.2 | 38.8 | 0.0 | 0.0 |
| classifier-aux-s1730 | both | 768 | 0.0 | 44.8 | 31.2 | 31.2 | 0.0 | 0.0 |
| classifier-aux-s1730 | lamp | 768 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| classifier-aux-s1730 | sham | 768 | 0.0 | 0.0 | 29.6 | 26.3 | 0.0 | 0.0 |
| classifier-aux-s1731 | fault | 768 | 100.0 | 12.0 | 19.0 | 81.0 | 0.0 | 0.0 |
| classifier-aux-s1731 | recorder | 768 | 100.0 | 29.0 | 29.2 | 70.8 | 0.0 | 0.0 |
| classifier-aux-s1731 | both | 768 | 0.0 | 6.0 | 12.4 | 12.4 | 0.0 | 0.0 |
| classifier-aux-s1731 | lamp | 768 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| classifier-aux-s1731 | sham | 768 | 0.0 | 0.0 | 15.9 | 13.8 | 0.0 | 0.0 |
| classifier-s1729 | fault | 768 | 0.0 | 29.8 | 26.6 | 26.6 | 0.0 | 0.0 |
| classifier-s1729 | recorder | 768 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| classifier-s1729 | both | 768 | 0.0 | 25.0 | 26.6 | 26.6 | 0.0 | 0.0 |
| classifier-s1729 | lamp | 768 | 100.0 | 50.0 | 100.0 | 0.0 | 0.0 | 100.0 |
| classifier-s1729 | sham | 768 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| classifier-s1730 | fault | 768 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| classifier-s1730 | recorder | 768 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| classifier-s1730 | both | 768 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| classifier-s1730 | lamp | 768 | 100.0 | 18.1 | 42.2 | 57.8 | 0.0 | 100.0 |
| classifier-s1730 | sham | 768 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| classifier-s1731 | fault | 768 | 0.0 | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| classifier-s1731 | recorder | 768 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| classifier-s1731 | both | 768 | 0.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| classifier-s1731 | lamp | 768 | 100.0 | 0.0 | 50.0 | 50.0 | 0.0 | 100.0 |
| classifier-s1731 | sham | 768 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## Carousel learners (development layouts)

| Measure | classifier-aux-s1729 | classifier-plain-s1729 | fixed-aux-s1729 | fixed-plain-s1729 |
|---|---:|---:|---:|---:|
| model_correct/all | 36.0 (n=1296) | 31.9 (n=1296) | 88.9 (n=1296) | 31.9 (n=1296) |
| model_correct/decisive | 36.0 (n=864) | 33.0 (n=864) | 83.3 (n=864) | 33.0 (n=864) |
| model_correct/easy | 36.1 (n=432) | 29.9 (n=432) | 100.0 (n=432) | 29.9 (n=432) |
| model_correct/held_out_triples | 35.4 (n=144) | 31.9 (n=144) | 0.0 (n=144) | 31.9 (n=144) |
| model_correct/seen_triples_decisive | 36.1 (n=720) | 33.2 (n=720) | 100.0 (n=720) | 33.2 (n=720) |
| model_identity_correct/all | 33.3 (n=1296) | 33.3 (n=1296) | 88.9 (n=1296) | 33.3 (n=1296) |
| model_identity_correct/decisive | 33.3 (n=864) | 33.3 (n=864) | 83.3 (n=864) | 33.3 (n=864) |
| model_identity_correct/easy | 33.3 (n=432) | 33.3 (n=432) | 100.0 (n=432) | 33.3 (n=432) |
| model_identity_correct/held_out_triples | 33.3 (n=144) | 33.3 (n=144) | 0.0 (n=144) | 33.3 (n=144) |
| model_identity_correct/seen_triples_decisive | 33.3 (n=720) | 33.3 (n=720) | 100.0 (n=720) | 33.3 (n=720) |
| opposite_order_identity_both_correct | 0.0 (n=432) | 0.0 (n=432) | 66.7 (n=432) | 0.0 (n=432) |
| tracker_correct/all | 100.0 (n=1296) | 100.0 (n=1296) | 100.0 (n=1296) | 100.0 (n=1296) |
| tracker_correct/decisive | 100.0 (n=864) | 100.0 (n=864) | 100.0 (n=864) | 100.0 (n=864) |
| tracker_correct/easy | 100.0 (n=432) | 100.0 (n=432) | 100.0 (n=432) | 100.0 (n=432) |
| tracker_correct/held_out_triples | 100.0 (n=144) | 100.0 (n=144) | 100.0 (n=144) | 100.0 (n=144) |
| tracker_correct/seen_triples_decisive | 100.0 (n=720) | 100.0 (n=720) | 100.0 (n=720) | 100.0 (n=720) |

## Decision-label curricula

| Run | Safe choice | Groups | Wall time |
|---|---:|---:|---:|
| easy_compare-s1729 | 49.7 | 0/192 | 10 min |
| full-cmp8-s1729 | 50.0 | 0/192 | 53 min |
| full-s1729 | 50.0 | 0/192 | 40 min |
| mixed-cmp0-s1729 | 85.4 | 136/192 | 53 min |
| mixed-cmp8-s1729 | 85.4 | 136/192 | 53 min |
| staged-s1729 | 50.0 | 0/192 | 40 min |
