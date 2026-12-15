# Afterimage preservation, 16 December 2026

The pre-pivot archive is local at `C:\Users\abhin\afterimage-preservation-2026-12-16`. It contains both workspaces, the pre-pivot manuscript, a Git bundle, handoff attachments, and checksums. The workspace sources are `C:\Users\abhin\afterimage` and the registered `memory-action` worktree. The last completed research snapshot before the pivot is `1c3d7a5`. The Git bundle also carries the plan commit `f1335aa`.

The bundle was restored into a temporary mirror. It restored seven local branches. The restored PDF from `1c3d7a5` matched the copied pre-pivot PDF. A SHA-256 manifest verifies 4,107 main run files and 2,815 worktree run files, including all non-cache run files present in both sources at verification. Tracked artifacts, upstream asset files, untracked Claude outputs, website media and 19 handoff attachments were copied. The backup is on the same disk. Recreate the Python environments from project configuration as needed. Previously missing checkpoints and external jobs cannot be reconstructed from an archive of the available workspace files.

For recovery, clone `afterimage-all-local-refs.bundle` into a separate location. Select the desired branch, then copy the corresponding runs or handoff files from the snapshot. See the snapshot's README and checksum manifest. The ordinary working branch continues the unified manuscript.
