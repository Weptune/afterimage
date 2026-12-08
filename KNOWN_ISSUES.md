# Known issues

- Sustained training and the optional curiosity study are pending.
- The upstream README names `play_learn.py` and a placeholder clone URL. The pinned checkout provides `play.py`.
- The present afterimage model substantially underpredicts visual differences between actions. The smoke study used one initialization per regime and four held-out layouts with two headings each. A larger, multi-seed study is needed for a generalization or memory claim.
- The published smoke checkpoint's posterior saturated on all 16 reveal frames in the initial memory transplant pairs. The model predicted no differences between the paired worlds. Training an unsaturated control and a memory-supervised variant is pending.
- No public afterimage repo URL is configured. The static page currently links to the pinned upstream repository and can show an afterimage GitHub link once a URL is supplied in its metadata.

- Donor geometry differs in only 47/100 of the headline development worlds. The intervention also replaces observed history. Interpret per-arm probe differences as differences in decodability.
- Partial/indirect recontact used an unmatched outbound turn in the original assay. The implementation is repaired. Refitting shared and arm-specific probes can also affect direct estimates.
- Exact five 3000-update checkpoints and raw training runs must be recovered from the original workspace or explicitly replaced with a fresh replication. The historical candidate manifest is stale.
- Active verification has yet to beat fixed and random looks reliably across seeds. A learned policy, timed correction and noisy-pose stress tests remain open.
