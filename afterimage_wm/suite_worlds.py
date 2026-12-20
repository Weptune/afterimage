"""Physical worlds for the transfer suite. Only the generator requires Pymunk.

Metres, seconds, radians. The first body carries the tracked marker. Objects
are circles (height 0) or boxes. Zero mass denotes static geometry.
"""
from __future__ import annotations

import math

import numpy as np
import pymunk as pm

SOURCE = ("intercept", "cascade", "redirect", "bank", "push", "flight")
HELD = ("pegs", "tether", "swing", "field")
WORLDS = SOURCE + HELD
SLOTS = 8
STEPS, SUB = 20, 12
DT = 1/240
# Body columns: x y vx vy angle angular_velocity radius_or_width height mass elasticity friction
# Scene: gravity_y damping actor fork_frame marker_x marker_y anchor_x anchor_y
#        rest_length spring_k spring_damping pinned field_omega


def sample(rng, world):
    u = rng.uniform
    scene = np.zeros(13)
    scene[1] = u(.63, .93)
    bodies = np.zeros((SLOTS, 11))
    n = 0

    def add(x, y, width=.055, height=0., mass=1., velocity=(0., 0.), angle=0.,
            bounce=.96, friction=.08):
        nonlocal n
        bodies[n] = (x, y, *velocity, angle, 0., width, height, mass, bounce, friction)
        n += 1

    def rail(x, y, w, h):
        add(x, y, w, h, mass=0, bounce=.97)

    if world == "intercept":
        # Moving target vanishes after the initial observation.
        add(.04, u(-.1, .1), velocity=(u(-.10, .05), u(-.25, .25)))
        add(-.46, u(-.08, .08))
        scene[2:4] = (1, rng.integers(2, 6))
        command = (1.1, 0., .38, .40)
    elif world == "cascade":
        add(u(.08, .16), u(-.024, .024))
        add(-.09, u(-.02, .02))
        add(-.30, u(-.016, .016))
        add(-.55, u(-.02, .02))
        scene[2] = 3
        command = (1.18, 0., .38, .095)
    elif world == "redirect":
        add(.26, u(-.04, .04))
        add(.01, u(-.016, .016))
        add(-.21, u(-.01, .01))
        add(-.49, u(-.02, .02), velocity=(u(1., 1.24), 0.))
        scene[2:4] = (1, rng.integers(4, 8))
        command = (0., 0., .44, .59)
    elif world in ("bank", "pegs"):
        add(-.67, u(-.1, .1), bounce=u(.87, .99))
        height = u(.29, .42)
        for sign in (-1, 1):
            rail(.05, sign*height, 2.45, .045)
        if world == "bank":
            rail(u(-.14, .15), u(-.085, .085), .06, u(.17, .29))
        else:
            for x, y in [(-.31, .01), (-.04, -.15), (-.04, .15), (.26, 0.), (.56, .13)]:
                add(x+u(-.03, .03), y+u(-.04, .04), u(.038, .063), mass=0)
        command = (1.61, 0., .39, 1.24)
    elif world == "push":
        w, h = u(.13, .21), u(.23, .31)
        add(-.04, u(-.04, .04), w, h, u(.8, 1.6), angle=u(-.32, .32),
            bounce=.25, friction=u(.35, .85))
        add(-.41, u(-.10, .10), mass=1.8, bounce=.3, friction=.85)
        scene[1:6] = (.24, 1, 0, 0, .46*h)
        command = (1.45, 0., .58, .52)
    elif world == "flight":
        add(-.67, u(-.16, .12), bounce=u(.64, .93), friction=.22)
        rail(.1, -.39, 3.4, .06)
        scene[0] = u(-5.1, -3.6)
        command = (1.15, .76, .46, 1.24)
    elif world == "tether":
        add(u(-.52, -.28), u(-.16, .16))
        scene[6:11] = (u(-.1, .1), u(.12, .32), u(.17, .29), u(12., 33.), u(.15, .6))
        command = (.26, 0., 1.35, 1.35)
    elif world == "swing":
        length = u(.39, .61)
        angle = u(-.87, .87)
        pivot = (u(-.08, .08), .32)
        add(pivot[0]+length*math.sin(angle), pivot[1]-length*math.cos(angle))
        scene[0] = u(-5., -2.8)
        scene[6:9] = (*pivot, length)
        scene[11] = 1
        command = (0., 0., 1.55, .93)
    elif world == "field":
        # Independent integrator, no rigid-body engine. Perpendicular acceleration.
        add(u(-.48, -.22), u(-.22, .22))
        scene[1] = 1.
        scene[12] = rng.choice([-1., 1.])*u(1.2, 4.7)
        command = (.55, 0., .87, 1.16)
    else:
        raise ValueError(world)
    # Vary the absolute origin, menu and ordering independently of the goals.
    offset = u(-.08, .08, 2)
    bodies[:n, :2] += offset
    if scene[8]:
        scene[6:8] += offset
    center, span = np.array(command[:2]), np.array(command[2:])
    grid = np.array([(x, y) for x in np.linspace(-1, 1, 5) for y in np.linspace(-1, 1, 5)])
    actions = center + span*(grid+u(-.085, .085, grid.shape))
    # Keep a neutral action on centered menus.
    if np.all(center == 0):
        actions[12] = 0
    rng.shuffle(actions)
    reference = center + span*rng.permutation([[u(-.85, .85), u(-.91, -.24)],
                                                [u(-.85, .85), u(.24, .91)]])
    return bodies, scene, actions, reference


def field_path(bodies, scene, action):
    t = np.arange(1, STEPS+1)*SUB*DT
    w = scene[12]
    initial = complex(*bodies[0, :2])
    v = complex(*(bodies[0, 2:4]+action))
    rotation = np.exp(1j*w*t)
    pos = initial+v*(rotation-1)/(1j*w)
    vel = v*rotation
    path = np.zeros((STEPS, SLOTS, 6), np.float32)
    path[:, 0, :4] = np.stack([pos.real, pos.imag, vel.real, vel.imag], -1)
    return path, np.zeros(STEPS, np.uint32)


def rollout(bodies, scene, action):
    """Reset all solver state for each candidate, including delayed commands."""
    if scene[12]:
        return field_path(bodies, scene, action)
    space = pm.Space()
    space.gravity = 0., scene[0]
    space.damping = scene[1]
    space.collision_slop = .0005
    objects, dynamic = [], []
    for i, (x, y, vx, vy, a, omega, w, h, m, e, f) in enumerate(bodies):
        if not w:
            break
        if m:
            inertia = pm.moment_for_box(m, (w, h)) if h else pm.moment_for_circle(m, 0, w)
            b = pm.Body(m, inertia)
            dynamic.append((i, b))
        else:
            b = pm.Body(body_type=pm.Body.STATIC)
        b.position, b.angle = (x, y), a
        b.velocity, b.angular_velocity = (vx, vy), omega
        shape = pm.Poly.create_box(b, (w, h)) if h else pm.Circle(b, w)
        shape.elasticity, shape.friction, shape.collision_type = e, f, i+1
        space.add(b, shape)
        objects.append(b)
    if scene[9]:
        space.add(pm.DampedSpring(space.static_body, objects[0], tuple(scene[6:8]), (0., 0.),
                                  *scene[8:11]))
    if scene[11]:
        joint = pm.PinJoint(space.static_body, objects[0], tuple(scene[6:8]), (0., 0.))
        joint.distance = scene[8]
        space.add(joint)
    path = np.broadcast_to(bodies[:, :6], (STEPS, SLOTS, 6)).astype(np.float32)
    events = np.zeros(STEPS, np.uint32)

    def contact(arbiter, space, data):
        i, j = sorted(s.collision_type-1 for s in arbiter.shapes)
        events[step] |= 1 << (i*(15-i)//2+j-i-1)

    space.on_collision(None, None, begin=contact)
    for step in range(STEPS):
        if step == int(scene[3]):
            obj = objects[int(scene[2])]
            obj.velocity = obj.velocity+tuple(action)
        for _ in range(SUB):
            space.step(DT)
        for i, b in dynamic:
            path[step, i] = (*b.position, *b.velocity, b.angle, b.angular_velocity)
    return path, events
