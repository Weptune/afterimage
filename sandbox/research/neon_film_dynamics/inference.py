"""Clean read-only inference interface for Neon Film Dynamics.

Shows how a future Afterimage sandbox integration can consume an optional checkpoint
while keeping every prediction explicitly labeled as an estimate and preserving the
frozen analytical baseline as the fallback.

Example:
  from inference import NeonFilmPredictor
  pred = NeonFilmPredictor.from_checkpoint("outputs/checkpoints/physics_residual_s11.pt")
  out = pred.predict_counterfactual(obs_sample)
"""
import numpy as np
import torch
from models import FilmDynamicsNet, TrainNorm, pack_torch_batch, pred_xy_to_uv, T_GRID


class NeonFilmPredictor:
    """Optional read-only inference wrapper around a trained FilmDynamicsNet checkpoint."""

    def __init__(self, net: FilmDynamicsNet, norm: TrainNorm, device: str = "cpu",
                 platt_a: float = 1.0, platt_c: float = 0.0, acquire_threshold: float = 0.35):
        self.device = torch.device(device)
        self.net = net.to(self.device).eval()
        self.norm = norm
        self.platt_a = float(platt_a)
        self.platt_c = float(platt_c)
        self.acquire_threshold = float(acquire_threshold)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device: str = None, **kwargs):
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net = FilmDynamicsNet(mode=c["mode"])
        net.load_state_dict(c["state_dict"])
        norm = TrainNorm.from_state_dict(c["norm"])
        return cls(net, norm, device=dev, **kwargs)

    @torch.no_grad()
    def predict_counterfactual(self, inp_dict: dict, query_idx: int = 0) -> dict:
        """Accepts a single observable scene+intervention dictionary (same schema as inputs.npz)
        and returns an explicitly labeled estimate: predicted path (px), analytical baseline path (px),
        calibrated failure risk P(>30mm), per-step reliability horizon, and second-film recommendation.
        """
        idx = np.array([query_idx], dtype=np.int64)
        if not bool(inp_dict["query_ok"][query_idx]):
            return {
                "status": "abstained_fit_failed",
                "is_estimate": True,
                "recommended_second_film": True,
                "reason": "Analytical scene fit failed; cannot apply physics-conditioned residual.",
            }
        batch = pack_torch_batch(inp_dict, self.norm, idx, self.device)
        out = self.net(batch)
        pred_xy = out["pred_xy"].cpu().numpy()
        uv_learned = pred_xy_to_uv(pred_xy, inp_dict, idx, self.net.mode)[0]
        uv_baseline = inp_dict["nom_uv"][query_idx]
        rk_logit = float(out["risk_logit"].cpu().item())
        risk_prob = float(1.0 / (1.0 + np.exp(-np.clip(self.platt_a * rk_logit + self.platt_c, -30.0, 30.0))))
        step_risk = (1.0 / (1.0 + np.exp(-np.clip(out["step_risk_logit"].cpu().numpy()[0], -30.0, 30.0))))
        bad_steps = np.flatnonzero(step_risk > 0.35)
        learned_sure_t = float(T_GRID[bad_steps[0]]) if len(bad_steps) > 0 else float(T_GRID[-1])
        exp_gain = float(out["value_pred"].cpu().item())

        return {
            "status": "estimate_ok",
            "is_estimate": True,
            "model_mode": self.net.mode,
            "t_grid_s": T_GRID.tolist(),
            "uv_estimate_px": uv_learned.tolist(),
            "uv_analytical_baseline_px": uv_baseline.tolist(),
            "failure_risk_30mm": round(risk_prob, 4),
            "expected_second_film_gain": round(exp_gain, 4),
            "learned_reliable_until_s": round(learned_sure_t, 3),
            "analytical_sure_until_s": round(float(inp_dict["sure_t"][query_idx]), 3),
            "recommended_second_film": bool(risk_prob >= self.acquire_threshold),
        }
