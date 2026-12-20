"""Shared goal language for the transfer suite. All objectives maximize [0,1]."""
import numpy as np

KNOWN = ("place", "rendezvous")
NEW = ("handoff", "clearance", "depart")
TASKS = KNOWN+NEW
MID = 11  # 600 ms
ACTIONS = 25


def marker(path, scene):
    """World XY of body 0's marked point, including the pushed block's rotation."""
    p = path[..., 0, :]
    theta = p[..., 4]
    c, s = np.cos(theta), np.sin(theta)
    dx, dy = scene[4:6]
    return p[..., :2]+np.stack([dx*c-dy*s, dx*s+dy*c], -1)


def queries(reference_paths, scene, rng):
    """Two independently commanded demonstrations, never candidates in the menu.

    Use noisy goal coordinates only. No demonstration index, trajectory, action
    or velocity is exposed. Each goal is a waypoint, a destination and a separately
    specified terminal speed. Speeds have no connection to the reference action.
    """
    marks = marker(reference_paths, scene)
    targets = marks[:, [MID, -1]]+rng.normal(0., .024, (2, 2, 2))
    return np.column_stack([targets.reshape(2, 4), rng.permutation([.22, .91])])


def reward(path, scene, actions, goal, task):
    """One objective and one goal applied identically to all candidate paths."""
    m = marker(path, scene)
    early = np.linalg.norm(m[:, MID]-goal[:2], axis=-1)
    end = np.linalg.norm(m[:, -1]-goal[2:4], axis=-1)
    place = np.exp(-.5*(end/.105)**2)
    meet = np.exp(-.5*(early/.080)**2)
    if task == "place":
        return place
    if task == "rendezvous":
        return meet
    nearest = np.linalg.norm(m[:, 6:14]-goal[:2], axis=-1).min(-1)
    visit = np.exp(-.5*(nearest/.105)**2)
    if task == "handoff":
        # Match the requested speed of the physical marker over the final 150 ms.
        speed = np.linalg.norm(np.diff(m[:, -4:], axis=1), axis=-1).mean(-1)/.05
        return .48*visit+.52*np.exp(-.5*((speed-goal[4])/.21)**2)
    if task == "clearance":
        # Stay clear of a protected point throughout the last 450 ms, using little impulse.
        closest = np.linalg.norm(m[:, MID:]-goal[2:4], axis=-1).min(-1)
        effort = np.linalg.norm(actions, axis=-1)
        return .8*(1-np.exp(-.5*(closest/.22)**2))+.2*np.exp(-.5*(effort/1.2)**2)
    if task == "depart":
        distance = np.linalg.norm(m[:, -1]-goal[:2], axis=-1)
        return .45*visit+.55*np.exp(-.5*((distance-.27)/.115)**2)
    raise ValueError(task)


def utilities(paths, scenes, actions, goals, tasks):
    """[family, objective, goal, action]. No dependence on simulator internals."""
    return np.array([[[reward(p, s, a, q, task) for q in qs] for task in tasks]
                     for p, s, a, qs in zip(paths, scenes, actions, goals, strict=True)])
