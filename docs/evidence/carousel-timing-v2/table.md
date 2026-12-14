# Evaluation v2: frozen checkpoints with all four timings crossed

Same 24 development layouts, appearances, histories and reveals as v1; each crossed with
(wait, dark) in (0,1), (0,2), (1,1), (1,2). Cells: decisive opposite-order pairs with both repairs right.

| Model | Readout | Split | w0d1 | w0d2 | w1d1 | w1d2 | All |
|---|---|---|---|---|---|---|---|
| equivariant | none | seen | 2/288 | 2/288 | 2/288 | 2/288 | 8/1152 |
| equivariant | none | held | 1/144 | 1/144 | 1/144 | 1/144 | 4/576 |
| equivariant-long | none | seen | 1/288 | 1/288 | 1/288 | 1/288 | 4/1152 |
| equivariant-long | none | held | 0/144 | 0/144 | 0/144 | 0/144 | 0/576 |
| equivariant-plabels | none | seen | 862/864 | 862/864 | 862/864 | 862/864 | 3448/3456 |
| equivariant-plabels | none | held | 426/432 | 426/432 | 426/432 | 426/432 | 1704/1728 |
| learned | commit | seen | 4320/4320 | 4320/4320 | 4320/4320 | 4320/4320 | 17280/17280 |
| learned | commit | held | 2160/2160 | 2160/2160 | 2160/2160 | 2160/2160 | 8640/8640 |
| learned | joint | seen | 4320/4320 | 4320/4320 | 4320/4320 | 4320/4320 | 17280/17280 |
| learned | joint | held | 2160/2160 | 2160/2160 | 2160/2160 | 2160/2160 | 8640/8640 |
| learned | marginal | seen | 1024/4320 | 1024/4320 | 1024/4320 | 1024/4320 | 4096/17280 |
| learned | marginal | held | 501/2160 | 501/2160 | 501/2160 | 501/2160 | 2004/8640 |
| rgb-components | rgb | seen | 864/864 | 864/864 | 864/864 | 864/864 | 3456/3456 |
| rgb-components | rgb | held | 0/432 | 0/432 | 0/432 | 0/432 | 0/1728 |
| rgb-decision | rgb | seen | 0/864 | 0/864 | 0/864 | 0/864 | 0/3456 |
| rgb-decision | rgb | held | 0/432 | 0/432 | 0/432 | 0/432 | 0/1728 |
| structured | commit | seen | 4320/4320 | 4320/4320 | 4320/4320 | 4320/4320 | 17280/17280 |
| structured | commit | held | 2160/2160 | 2160/2160 | 2160/2160 | 2160/2160 | 8640/8640 |
| structured | joint | seen | 4320/4320 | 4320/4320 | 4320/4320 | 4320/4320 | 17280/17280 |
| structured | joint | held | 2160/2160 | 2160/2160 | 2160/2160 | 2160/2160 | 8640/8640 |
| structured | marginal | seen | 0/4320 | 0/4320 | 0/4320 | 0/4320 | 0/17280 |
| structured | marginal | held | 0/2160 | 0/2160 | 0/2160 | 0/2160 | 0/8640 |
| unstructured | none | seen | 0/4320 | 0/4320 | 0/4320 | 0/4320 | 0/17280 |
| unstructured | none | held | 0/2160 | 0/2160 | 0/2160 | 0/2160 | 0/8640 |
| unstructured-long | none | seen | 0/288 | 0/288 | 0/288 | 0/288 | 0/1152 |
| unstructured-long | none | held | 0/144 | 0/144 | 0/144 | 0/144 | 0/576 |
| unstructured-plabels | none | seen | 19/864 | 19/864 | 19/864 | 19/864 | 76/3456 |
| unstructured-plabels | none | held | 11/432 | 11/432 | 11/432 | 11/432 | 44/1728 |
