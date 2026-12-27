// Separate Node CLI wrapper for export_production/epistemic_selector.mjs.
// Kept separate from the browser-loadable epistemic_selector.mjs so browser apps
// can import epistemic_selector.mjs cleanly without node:fs or process dependencies.
import { readFileSync } from 'node:fs'
import { decideFromObservableMetrics, EPISTEMIC_POLICY_SPEC } from './epistemic_selector.mjs'

if (process.argv[2] === '--batch-metrics') {
  const payload = JSON.parse(readFileSync(process.argv[3], 'utf8'))
  const decisions = payload.map(r => decideFromObservableMetrics(r.query_ok, r.nom_hit_untouched, r.max_spread_m))
  process.stdout.write(JSON.stringify({ spec: EPISTEMIC_POLICY_SPEC, decisions }))
} else {
  process.stdout.write(JSON.stringify({ spec: EPISTEMIC_POLICY_SPEC }))
}
