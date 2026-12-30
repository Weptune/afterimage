import json
import unittest
from dataclasses import replace

from .counterfactual_engine import CounterfactualEngine
from .warehouse_api import open_world, run
from .warehouse_scene import (
    WarehousePhysicsBackend, create_warehouse_world, infer_warehouse_conveyor_from_recording,
    simulate_warehouse_rollout, make_warehouse_action_bank,
)
from .world_model import UnifiedWorldModel
from .world_state import ObservationRecord


class WarehouseTests(unittest.TestCase):
    def test_load_from_two_recordings_not_from_demo_constants(self):
        world = create_warehouse_world()
        belt = world.entities["conv_01"].properties
        for mass in (2., 4.):
            world.entities["pkg_01"].properties["mass_kg"].value = mass
            world.refresh_revision()
            act = [5.4,0.,0.1]
            raw = simulate_warehouse_rollout(world, act, override_belt_accel_x=1.,
                                             override_belt_drift_z=-1., override_load_sens=.2)
            record = ObservationRecord(str(mass),"Measured",act,raw["timestamps"],raw["path"],raw["end_pos"])
            result = infer_warehouse_conveyor_from_recording(world, record, [])
            self.assertTrue(result["surprise_detected"])
            world.add_observation(record)
            if mass == 2:
                self.assertEqual(belt["load_sensitivity"].status,"uncertain")
                self.assertNotIn("load_sensitivity",result["inferred_params"])
        self.assertAlmostEqual(belt["load_sensitivity"].value,.2,places=3)
        self.assertEqual(belt["load_sensitivity"].status,"inferred")
        self.assertEqual(world.physical_memory.for_entity("conv_01")[0].evidence_obs_ids,["2.0","4.0"])

    def test_layout_roundtrip_and_rejections(self):
        spec = dict(schema_version="warehouse-layout-1",start=[0,0],mass_kg=2,friction=.24,
                    conveyor=[2.6,0,3,1.5],fragile=[4.6,1],barrier=[3.5,-1],bay=[6.3,.2])
        w = open_world(spec)
        self.assertEqual(w.entities["bay_01"].pose[::2][:2],[6.3,.2])
        self.assertEqual(open_world(w.to_dict()).revision,w.revision)
        for bad in [dict(spec,mass_kg=-4),dict(spec,conveyor=[1,2,-3,1]),dict(spec,extra=0)]:
            with self.assertRaises(ValueError):
                open_world(bad)
        with self.assertRaises(ValueError):
            run(dict(op="observe",world=w.to_dict(),recording=None))

    def test_revised_bank_matches_cold_run_and_no_invalid_reuse(self):
        a = run(dict(op="start"))
        b = run(dict(op="probe",world=a["snapshot"]))
        cold = run(dict(op="open",world=b["snapshot"]))
        self.assertEqual(b["routes"],cold["routes"])
        self.assertEqual(b["digest"],cold["digest"])
        self.assertGreater(b["recomputed"],0)
        self.assertLess(b["recomputed"],256)
        with self.assertRaises(ValueError):
            run(dict(op="verify",world=b["snapshot"],digest=a["digest"],id="WH074"))
        with self.assertRaises(ValueError):
            run(dict(op="observe",world=a["snapshot"],recording=dict(b["observed"],mass_kg=3)))
        with self.assertRaises(ValueError):
            run(dict(op="observe",world=a["snapshot"],recording=dict(b["observed"],timestamps=[0]*21)))
        with self.assertRaises(ValueError):
            run(dict(op="use_trial",world=a["snapshot"],recording=b["observed"],digest=a["digest"],id="WH074"))
        changed=json.loads(b["snapshot"])
        changed["entities"][0]["pose"][0]+=1
        with self.assertRaises(ValueError):
            open_world(changed)

    def test_reject_changed_bound_ticket_before_grading(self):
        e = CounterfactualEngine(UnifiedWorldModel(physics_backend=WarehousePhysicsBackend()))
        w = create_warehouse_world()
        ids,acts = make_warehouse_action_bank()
        goal = {"target_xz":[6.2,.1]}
        t = e.imagine(w,ids[:3],acts[:3],goal)["ticket"]
        for bad in [replace(t,action_id="WH222"),replace(t,action=[0,0,0]),replace(t,forecast_digest="old")]:
            with self.assertRaises(ValueError):
                e.verify_bound(w,bad,goal,lambda *_:self.fail("stale selection reached verifier"))
