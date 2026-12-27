# Film dynamics research

This directory contains experiments on estimating motion from side-view observations and predicting a different release or a moved surface. The editor uses the [application code](../../src/film-course.js). The modules in [export_production](export_production/) are research implementations. They do not replace the default solver.

## Read the results

- [Protocol](PROTOCOL.md), [first pilot](REPORT.md) and [model card](MODEL_CARD.md)
- [Experiments through Pass 18](outputs_v2/REPORT_V2.md) and [failure log](FAILURE_LOG.md)
- [Application video evaluations](../../benchmark/film/README.md) and [course evaluations](../../benchmark/course/README.md)

The reports use the original local experiment IDs. The public equivalent of the application baseline at 03ffdfa is 51fe436. The public research series ends at eac2b4c. These commits include portable file paths and contributor attribution.

The 240 requests in the Pass 18 feasibility study share 12 synthetic layouts. The fitter receives noisy simulated tracks with supplied measurements. The reference has additional physics information. Their score difference cannot establish the benefit of training a model. A subsequent geometry check found more than 1 mm of endpoint overlap in 35 of 240 target trajectories and 23 of 120 demonstrations. Treat contact-sensitive results as provisional. The browser upload check uses a rendered clip and known surfaces. It tests the pipeline without measuring general accuracy on phone footage.

## Run checks

Use Node 22 or newer. Run npm ci in sandbox first, then run the following from this directory.

~~~sh
node test_gate_failclosed.mjs
node test_nonnewtonian_m1_fitter.mjs
node test_contact_geometry_snapper.mjs
~~~

For the upload smoke test, install Playwright Chromium from sandbox, put FFmpeg on PATH and set AFTERIMAGE_PYTHON to a Python interpreter with NumPy. The default interpreter is python.

~~~sh
node test_browser_upload_smoke.cjs
~~~

The standalone demonstration checks test_epistemic_demo.cjs, test_nonnewtonian_demo.cjs and test_video_rescue_demo.cjs use the archived HTML fixtures and save local previews. The full test_cross_runtime_export.py check additionally requires the development input archives under data/dev_id and data/dev_ood. Generated datasets, checkpoints and local review folders are excluded.

Some historical diagnostics depend on additional review files. AFTERIMAGE_REVIEW_26DEC points to the directory containing the development contact CSVs for Passes 1 and 3. AFTERIMAGE_REVIEW_PASS17 points to the decoded observation and target JSON files for the Pass 18 controls. The defaults are data/review-26dec and data/review-pass17. Keep historical study outputs intact when rerunning experiments by using a separate checkout.
