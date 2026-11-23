import numpy as np
import matplotlib.pyplot as plt

t = np.linspace(0, 10, 500)
y = np.exp(-0.3 * t) * np.sin(2 * np.pi * 0.8 * t)

plt.figure(figsize=(8, 4))
plt.plot(t, y)
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.title("Smoke test — if you can see this, the stack works")
plt.grid(True)
plt.tight_layout()
plt.show()