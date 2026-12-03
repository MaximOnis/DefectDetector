import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np

x = np.array([0.41, 0.58, 1.52, 2.8, 6, 18])
y = np.array([27.3, 27.96, 38.3, 43.13, 68.48, 175.53])

yerr = np.array([
    [2.31, 2.13, 4.09, 1.82, 1.14, 20.45],  # Вниз
    [4.55, 3.95, 4.28, 3.20, 1.79, 21.72]   # Вгору
])

plt.errorbar(
    x, y,
    yerr=yerr,
    fmt='o-',
    capsize=6,
    capthick=2,
    elinewidth=2,
    markersize=7,
    color='steelblue',
    ecolor='steelblue',
    markerfacecolor='#17658a',
    markeredgecolor='white'
)

plt.plot(x, y, 'o:r')
plt.xlabel("Кількість пікселів, млн")
plt.ylabel("Час виконання, мс")
plt.grid(True, alpha=0.3)
plt.show()