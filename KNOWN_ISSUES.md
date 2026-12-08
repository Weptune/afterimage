# Known issues

- Sustained training and the optional curiosity study are pending.
- The upstream README names `play_learn.py` and a placeholder clone URL. The pinned checkout provides `play.py`.
- The present afterimage model substantially underpredicts visual differences between actions. The smoke study used one initialization per regime and four held-out layouts with two headings each. A larger, multi-seed study is needed for a generalization or memory claim.
- The published smoke checkpoint's posterior saturated on all 16 reveal frames in the initial memory transplant pairs. The model predicted no differences between the paired worlds. The subsequent layer-normalized models and the Study 0 visual-memory variant are described in the README.
- No public afterimage repo URL is configured. The static page currently links to the pinned upstream repository and can show an afterimage GitHub link once a URL is supplied in its metadata.

- Donor geometry differs in only 47/100 of the headline development worlds. The intervention also replaces observed history. Interpret per-arm probe differences as differences in decodability.
- Partial/indirect recontact used an unmatched outbound turn in the original assay. The implementation is repaired. Refitting shared and arm-specific probes can also affect direct estimates.
- The original training workspace is unavailable. Five replacement checkpoints have recorded hashes in the [replication report](docs/evidence/dream-replication-20261208/README.md). Their precision and weights differ from the historical CPU study. The original candidate manifest applies only to that historical record.
- Active verification has yet to beat fixed and random looks reliably across seeds. A learned policy, timed correction and noisy-pose stress tests remain open.
