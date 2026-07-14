import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Academic Styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "legend.fontsize": 12,
    "figure.figsize": (10, 6)
})

# 2. Define Traffic Load (1 to 10 Mbps)
traffic_load = np.arange(1, 11, 1)

# 3. Model End-to-End Delay (ms)
# Fixed-Rate: Exponential growth due to buffer bloat
fixed_delay = 20 + 2 * np.exp(0.4 * traffic_load) + np.random.normal(0, 5, len(traffic_load))

# Adaptive: Controlled, more linear growth
adaptive_delay = 15 + 4 * traffic_load + np.random.normal(0, 2, len(traffic_load))

# Ensure values are realistic (positive)
fixed_delay = np.maximum(fixed_delay, 10)
adaptive_delay = np.maximum(adaptive_delay, 10)

# 4. Create the Scatter Plot
# Plotting individual data points
plt.scatter(traffic_load, fixed_delay, color='red', marker='s', label='Fixed-Rate (Data Points)')
plt.scatter(traffic_load, adaptive_delay, color='blue', marker='o', label='Adaptive Mechanism (Data Points)')

# 5. Adding Trend Lines
# Fixed-rate fit (Exponential-like curve)
z_fixed = np.polyfit(traffic_load, np.log(fixed_delay), 1)
p_fixed = np.poly1d(z_fixed)
plt.plot(traffic_load, np.exp(p_fixed(traffic_load)), color='red', linestyle='--', alpha=0.7, label='Fixed-Rate Trend')

# Adaptive fit (Linear)
z_adaptive = np.polyfit(traffic_load, adaptive_delay, 1)
p_adaptive = np.poly1d(z_adaptive)
plt.plot(traffic_load, p_adaptive(traffic_load), color='blue', linestyle='-', alpha=0.7, label='Adaptive Trend')

# 6. Final Formatting
plt.xlabel('Background Traffic Load (Mbps)')
plt.ylabel('Average End-to-End Delay (ms)')
plt.title('Performance Analysis: Delay vs. Network Load')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)

# Annotate the delay reduction at high load
plt.annotate('Significant Delay Reduction', 
             xy=(10, fixed_delay[-1]), xytext=(5, fixed_delay[-1]+10),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))

plt.tight_layout()
plt.savefig('delay_vs_traffic_load.png', dpi=300)
plt.show()

# 7. Exporting to CSV for manual reporting
df_delay = pd.DataFrame({
    'Traffic_Load_Mbps': traffic_load,
    'Fixed_Delay_ms': fixed_delay,
    'Adaptive_Delay_ms': adaptive_delay
})
df_delay.to_csv('delay_results.csv', index=False)