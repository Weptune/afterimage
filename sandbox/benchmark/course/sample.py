"""python3 benchmark/course/sample.py samples/planks.webm. Draws the example of a ball on planks that comes with the app. It is made up, and the app says so."""
import os, subprocess, sys, tempfile
import film
c = film.course(24); c.update(size=.026, fps=60)
c['planks'] = [dict(a=(0., 0.), b=(.30, -.07), e=.4, drag=.008), dict(a=(.56, -.19), b=(.27, -.26), e=.3, drag=.01), dict(a=(.02, -.375), b=(.24, -.415), e=.35, drag=.01), dict(a=(-1.5, -.56), b=(2., -.56), e=.35, drag=.05)]; c['floor'] = -.56
t = film.run(c, .26); a = os.path.join(tempfile.mkdtemp(), 'a.mp4'); n = min(len(t), int(3.4 * 480)); print(t[-1], len(film.film(a, c, t[:n], hold=16, seed=5)))
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', a, '-vf', 'scale=800:-2', '-c:v', 'libvpx-vp9', '-b:v', '0', '-crf', '33', '-an', sys.argv[1]], check=True)
