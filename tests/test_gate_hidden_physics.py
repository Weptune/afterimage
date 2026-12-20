"""Analytic motion, held-out boundaries and inference controls. No torch required."""
import unittest

import numpy as np

from afterimage_wm.audit_hidden import library
from afterimage_wm.build_hidden import PUBLIC, groups, make
from afterimage_wm.hidden_physics import DT, NOMINAL, bounds, layout, simulate
from afterimage_wm.score_hidden import controls, metrics


class HiddenTests(unittest.TestCase):
    def test_twins_and_holdouts(self):
        for regime,factor in groups("probe"):
            z = make("probe",regime,factor,8)
            t = z["truth"]["twin"]
            self.assertEqual(set(z["inputs"]),set(PUBLIC))
            for x in [*z["inputs"].values(), z["goals"]["goals"]]:
                np.testing.assert_array_equal(x,x[t])
            for x in (z["clips"]["observed"],z["truth"]["target"]):
                self.assertTrue((np.linalg.norm(x-x[t],axis=-1).max((1,2))>.05).all())
            if regime!="familiar":
                with self.assertRaises(ValueError):
                    make("train",regime,factor,8)

    def test_closed_form_reflection(self):
        b = layout(np.random.default_rng(12),1)[0]["bodies"]
        p = np.array([NOMINAL])
        p[0,0] = 1.25
        actions = np.array([[[1.8,0.],[.3,0.]]])
        x = simulate(b,actions,p)[0,:,:,0]
        t = DT*np.arange(1,21)
        free = b[0,0,0]+(actions[0,:,0,None]/1.25)*(1-np.exp(-.48*t))/.48
        wall = bounds(b)[1][0,0]
        self.assertGreater(free[0,-1],wall)
        np.testing.assert_allclose(x,np.minimum(free,wall)-.7*np.maximum(free-wall,0),atol=1e-7)

    def test_dry_stop_and_turn(self):
        b = layout(np.random.default_rng(8),1)[0]["bodies"]
        p = np.array([[1.,0.,.7,1.,0.]])
        a = np.array([[[.3,0.]]])
        path = simulate(b,a,p)[0,0]-b[0,0,:2]
        np.testing.assert_allclose(path[5:,0],.045,atol=1e-7)
        p[0,3:] = 0.,2.
        t = np.arange(1,21)*DT
        arc = .15*np.stack((np.sin(2*t),1-np.cos(2*t)),1)
        np.testing.assert_allclose(simulate(b,a,p)[0,0]-b[0,0,:2],arc,atol=2e-6)

    def test_controls_and_score_bounds(self):
        for regime,factor in groups("probe"):
            z = make("probe",regime,factor,6)
            d, obs, truth = z["inputs"],z["clips"]["observed"],z["truth"]
            forecasts = controls(d,obs)
            forecasts.update(library(d,obs))
            forecasts["perfect"] = truth["target"]
            forecasts["swap"] = truth["target"][truth["twin"]]
            r = metrics(d,truth,z["goals"]["goals"],forecasts)
            methods = r["methods"]
            self.assertLessEqual(methods["nominal"]["above_blind"],1e-10)
            self.assertAlmostEqual(methods["nominal"]["matched_minus_swapped"],0.)
            self.assertGreaterEqual(methods["nominal"]["mean_error_mm"]+1e-4,r["blind_error_floor_mm"])
            self.assertAlmostEqual(methods["perfect"]["utility"],r["informed"])
            self.assertAlmostEqual(methods["swap"]["swapped"],r["informed"])
            self.assertLess(methods["library"]["mean_error_mm"],.01)
            if regime!="new_law":
                self.assertLess(methods["source_id"]["mean_error_mm"],.01)
            self.assertGreater(r["utility_gap"],0.)

    def test_reproducible(self):
        a = make("probe","new_law","curl",3)
        b = make("probe","new_law","curl",3)
        for section,table in a.items():
            for key,x in table.items():
                np.testing.assert_array_equal(x,b[section][key])


if __name__ == "__main__":
    unittest.main()
