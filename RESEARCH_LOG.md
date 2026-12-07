# Research log

## 2026-12-07

The first question is whether the model can roll forward after the sensor stream is severed. The source audit identified two different upstream paths: offline training consumes pre-action frames, while interactive observation conditioning reads the post-action frame. The reproduction harness will trace these paths before comparing outputs.
