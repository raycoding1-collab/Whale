"""Synthesised underwater soundtrack: deep rumble, moving water, bubbles and a humpback phrase with a long ocean echo."""
import sys, wave, numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
import film
SR, D = 48000, film.SECONDS; N = SR*D; t = np.arange(N)/SR; rng = np.random.default_rng(4)
def band(x, lo, hi): return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)
def note(at, dur, f, gain, pan, rough=0.):
    """Gliding tone with whale-like harmonics; f is a list of pitches it slides through."""
    n = int(dur*SR); u = np.linspace(0, 1, n); hz = np.interp(u, np.linspace(0, 1, len(f)), f)*(1+.012*np.sin(2*np.pi*4.6*u*dur))
    ph = 2*np.pi*np.cumsum(hz)/SR; x = sum(a*np.sin(k*ph+k) for k, a in ((1, 1), (2, .42), (3, .20), (4, .09), (5, .04)))
    x *= (1+rough*np.sin(2*np.pi*27*u*dur))*np.sin(np.pi*u)**.7*gain; i = int(at*SR); m = min(n, N-i)
    song[0, i:i+m] += x[:m]*np.cos(pan*np.pi/2); song[1, i:i+m] += x[:m]*np.sin(pan*np.pi/2)
song = np.zeros((2, N))
for a in ((1.2, 2.6, [150, 210, 190, 120], .50, .35), (4.4, 1.7, [320, 470, 430], .30, .60, .2), (6.6, 3.1, [110, 95, 150, 85], .60, .40, .35),
          (10.2, 1.4, [520, 760, 690], .20, .72), (11.9, 1.5, [500, 820, 610], .20, .70), (13.6, 3.4, [170, 260, 240, 130], .50, .35), (17.0, 2.4, [130, 180, 90], .45, .45)): note(*a)
L = int(4.5*SR); e = np.exp(-np.arange(L)/SR*1.5); wet = np.stack([fftconvolve(c, band(rng.normal(0, 1, L), 90, 2600)*e)[:N] for c in song]); wet /= np.abs(wet).max()
swell = 1+.35*np.sin(2*np.pi*.08*t); rise = np.clip(t/D, 0, 1)**2
bed = np.stack([band(rng.normal(0, 1, N), 24, 95)*1.5*swell+band(rng.normal(0, 1, N), 180, 900)*(.07+.10*rise)*swell for _ in range(2)])
bub = np.zeros((2, N))
for at in np.sort(rng.uniform(.5, D-.5, 70)):
    n = int(rng.uniform(.03, .09)*SR); u = np.arange(n)/SR; f = rng.uniform(420, 1500); x = np.sin(2*np.pi*(f*u+f*2.2*u*u))*np.exp(-u*55); i = int(at*SR); p = rng.uniform(.2, .8); g = rng.uniform(.01, .05)
    bub[0, i:i+n] += x*g*(1-p); bub[1, i:i+n] += x*g*p
mix = song*.30+wet*.42+bed*.32+bub; mix *= np.clip(t/1.5, 0, 1)*np.clip((D-t)/2., 0, 1); mix *= .80/np.abs(mix).max()
with wave.open(sys.argv[1], "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix.T*32767).astype("<i2").tobytes())
print(f"sound {D}s peak {np.abs(mix).max():.2f} rms {np.sqrt((mix**2).mean()):.3f}")
