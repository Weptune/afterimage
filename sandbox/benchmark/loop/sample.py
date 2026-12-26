"""python3 benchmark/loop/sample.py samples/ramp.webm. Draws the example of a ball on a ramp that comes with the app. It is made up, and the app says so."""
import subprocess, sys, tempfile, os
import numpy as np
import film, setup
d = setup.desk(1); n = 14; d.update(size=.04, kind='curved', seed=1003, parts=[(.32 / n, 24 * (1 - (i + .5) / n)) for i in range(n)], inertia=.4, mass=.03, drag_table=.075 * .02, drag_ramp=.004 * .02, tilt=0)
d['camera'].update(yaw=1., pitch=4., roll=.6, bend=0., noise=2., fps=60, far=1.4, view=1.05); film.looks = lambda d: (np.array((40, 60, 220), np.float32), True, True)
t = setup.run(d, .24); print(t[-1]); a = os.path.join(tempfile.mkdtemp(), 'a.mp4'); film.film(a, d, t, 25, 3, after=.3)
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', a, '-vf', 'scale=640:-2', '-c:v', 'libvpx-vp9', '-b:v', '0', '-crf', '30', '-an', sys.argv[1]], check=True)
