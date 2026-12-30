# Retry

Run the [Blindside export](../blindside/README.md#build-from-source) once from the repository root. Then run `npm --prefix sandbox run test:revision` to build and check both standalone pages, or `npm --prefix sandbox run build:revision` to build only. Open `sandbox/dist/Afterimage-Retry.html` in a WebGL2 browser.

Choose the puck, crate or arm. Try the first command, then click **Learn from miss**. The frozen v6 model uses that trace with the three prior demonstrations to update its forecasts and choose again. No weights change.

The three synthetic scenarios were selected to illustrate successful retries. `scenes.json` contains the prepared model inputs and recorded results of the two selected commands at two simulation rates. The page computes revisions and rankings locally, checks that its choices match the recorded commands and plays back those outcomes. It cannot verify arbitrary new commands. For live simulation see the [Warehouse lab](../WAREHOUSE.md).
