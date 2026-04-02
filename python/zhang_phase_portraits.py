"""
Zhang Financial Risk Model - Phase Portraits and Nullclines
Nonlinear Dynamics & Chaos Project - Week 1, Days 3-4

System:
  dx/dt = a(y - x) + yz        (occurrence risk)
  dy/dt = cx - y - xz          (analysis risk)
  dz/dt = xy - bz              (control risk)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint, solve_ivp
from mpl_toolkits.mplot3d import Axes3D

# Parameters
a = 10
b = 8/3
c = 28

def zhang_system(t, state, a, b, c):
    """Zhang Financial Risk Model ODEs"""
    x, y, z = state
    dxdt = a * (y - x) + y * z
    dydt = c * x - y - x * z
    dzdt = x * y - b * z
    return [dxdt, dydt, dzdt]

def zhang_system_odeint(state, t, a, b, c):
    """Format for odeint (state, t order)"""
    return zhang_system(t, state, a, b, c)

# Equilibrium points
E0 = np.array([0, 0, 0])
E_plus = np.array([np.sqrt(b*(c-1)), np.sqrt(b*(c-1)), c-1])
E_minus = np.array([-np.sqrt(b*(c-1)), -np.sqrt(b*(c-1)), c-1])

print("=" * 60)
print("ZHANG FINANCIAL RISK MODEL - PHASE PORTRAITS")
print("=" * 60)
print(f"\nGenerating phase portraits for a={a}, b={b:.4f}, c={c}")

# Time span
t_span = (0, 100)
t_eval = np.linspace(0, 100, 10000)

# Multiple initial conditions for different trajectories
np.random.seed(42)
initial_conditions = [
    [1.0, 1.0, 1.0],
    [0.1, 0.1, 0.1],
    [-1.0, -1.0, 1.0],
    [10.0, 10.0, 10.0],
    [-10.0, -10.0, 10.0],
    [5.0, -5.0, 20.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
]

# Integrate trajectories
print("\nIntegrating trajectories from multiple initial conditions...")
trajectories = []
for i, ic in enumerate(initial_conditions):
    sol = solve_ivp(zhang_system, t_span, ic, args=(a, b, c), 
                    t_eval=t_eval, method='RK45', max_step=0.01)
    trajectories.append(sol)
    print(f"  IC {i+1}: ({ic[0]:.1f}, {ic[1]:.1f}, {ic[2]:.1f}) - completed")

# ============================================================
# Figure 1: 3D Phase Portrait with Butterfly Attractor
# ============================================================
print("\nGenerating 3D phase portrait...")
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

# Plot trajectories (use later portion to show attractor)
colors = plt.cm.tab10(np.linspace(0, 1, len(trajectories)))
for sol, col in zip(trajectories, colors):
    # Skip transient (first 20%)
    start_idx = len(sol.t) // 5
    ax.plot(sol.y[0, start_idx:], sol.y[1, start_idx:], sol.y[2, start_idx:], 
            alpha=0.7, linewidth=0.3, color=col)

# Plot equilibrium points
ax.scatter(*E0, color='green', s=100, marker='o', label=f'E0 (Saddle)', zorder=5)
ax.scatter(*E_plus, color='red', s=100, marker='^', label=f'E+ (Saddle-Focus)', zorder=5)
ax.scatter(*E_minus, color='blue', s=100, marker='v', label=f'E- (Saddle-Focus)', zorder=5)

ax.set_xlabel('x (Occurrence Risk)', fontsize=12)
ax.set_ylabel('y (Analysis Risk)', fontsize=12)
ax.set_zlabel('z (Control Risk)', fontsize=12)
ax.set_title(f'Zhang Financial Risk Model - Butterfly Attractor\n(a={a}, b={b:.2f}, c={c})', fontsize=14)
ax.legend(loc='upper left')

plt.tight_layout()
plt.savefig('figures/zhang_3d_attractor.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/zhang_3d_attractor.png")

# ============================================================
# Figure 2: 2D Phase Portraits (Three Projections)
# ============================================================
print("\nGenerating 2D phase portrait projections...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Use one long trajectory for cleaner visualization
sol_main = solve_ivp(zhang_system, (0, 200), [1.0, 1.0, 1.0], args=(a, b, c),
                     t_eval=np.linspace(0, 200, 50000), method='RK45', max_step=0.01)
start_idx = len(sol_main.t) // 4  # Skip transient

# x-y projection
ax = axes[0]
ax.plot(sol_main.y[0, start_idx:], sol_main.y[1, start_idx:], 'b-', linewidth=0.2, alpha=0.7)
ax.scatter(*E0[:2], color='green', s=80, marker='o', zorder=5, label='E0')
ax.scatter(*E_plus[:2], color='red', s=80, marker='^', zorder=5, label='E+')
ax.scatter(*E_minus[:2], color='blue', s=80, marker='v', zorder=5, label='E-')
ax.set_xlabel('x (Occurrence Risk)', fontsize=12)
ax.set_ylabel('y (Analysis Risk)', fontsize=12)
ax.set_title('x-y Projection', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_aspect('equal', 'box')

# y-z projection
ax = axes[1]
ax.plot(sol_main.y[1, start_idx:], sol_main.y[2, start_idx:], 'b-', linewidth=0.2, alpha=0.7)
ax.scatter(E0[1], E0[2], color='green', s=80, marker='o', zorder=5, label='E0')
ax.scatter(E_plus[1], E_plus[2], color='red', s=80, marker='^', zorder=5, label='E+')
ax.scatter(E_minus[1], E_minus[2], color='blue', s=80, marker='v', zorder=5, label='E-')
ax.set_xlabel('y (Analysis Risk)', fontsize=12)
ax.set_ylabel('z (Control Risk)', fontsize=12)
ax.set_title('y-z Projection', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

# x-z projection
ax = axes[2]
ax.plot(sol_main.y[0, start_idx:], sol_main.y[2, start_idx:], 'b-', linewidth=0.2, alpha=0.7)
ax.scatter(E0[0], E0[2], color='green', s=80, marker='o', zorder=5, label='E0')
ax.scatter(E_plus[0], E_plus[2], color='red', s=80, marker='^', zorder=5, label='E+')
ax.scatter(E_minus[0], E_minus[2], color='blue', s=80, marker='v', zorder=5, label='E-')
ax.set_xlabel('x (Occurrence Risk)', fontsize=12)
ax.set_ylabel('z (Control Risk)', fontsize=12)
ax.set_title('x-z Projection', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

plt.suptitle(f'Zhang Financial Risk Model - 2D Projections (a={a}, b={b:.2f}, c={c})', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('figures/zhang_2d_projections.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/zhang_2d_projections.png")

# ============================================================
# Figure 3: Nullclines Analysis (2D slices)
# ============================================================
print("\nGenerating nullcline analysis...")

# For 2D visualization, we fix z at z* = c-1 (the equilibrium value)
z_fixed = c - 1

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Create mesh for vector field
x_range = np.linspace(-20, 20, 25)
y_range = np.linspace(-20, 20, 25)
X, Y = np.meshgrid(x_range, y_range)

# dx/dt = 0 nullcline: a(y-x) + y*z = 0 => y = ax/(a+z)
# dy/dt = 0 nullcline: cx - y - xz = 0 => y = (c-z)x

# Panel 1: Nullclines in x-y plane at z = z*
ax = axes[0]
x_nullcline = np.linspace(-20, 20, 200)

# dx/dt = 0: y = ax/(a+z)
y_null_x = a * x_nullcline / (a + z_fixed)
ax.plot(x_nullcline, y_null_x, 'r-', linewidth=2, label=r'$\dot{x}=0$ nullcline')

# dy/dt = 0: y = (c-z)x
y_null_y = (c - z_fixed) * x_nullcline
ax.plot(x_nullcline, y_null_y, 'b-', linewidth=2, label=r'$\dot{y}=0$ nullcline')

# Vector field (projected)
U = a * (Y - X) + Y * z_fixed
V = c * X - Y - X * z_fixed
# Normalize for better visualization
magnitude = np.sqrt(U**2 + V**2)
magnitude[magnitude == 0] = 1
U_norm = U / magnitude
V_norm = V / magnitude

ax.quiver(X, Y, U_norm, V_norm, alpha=0.5, color='gray')

# Mark equilibria
ax.scatter(*E0[:2], color='green', s=150, marker='o', zorder=5, edgecolors='black', linewidth=2)
ax.scatter(*E_plus[:2], color='red', s=150, marker='^', zorder=5, edgecolors='black', linewidth=2)
ax.scatter(*E_minus[:2], color='blue', s=150, marker='v', zorder=5, edgecolors='black', linewidth=2)

ax.set_xlim(-20, 20)
ax.set_ylim(-20, 20)
ax.set_xlabel('x (Occurrence Risk)', fontsize=12)
ax.set_ylabel('y (Analysis Risk)', fontsize=12)
ax.set_title(f'x-y Phase Plane with Nullclines (z = {z_fixed:.0f})', fontsize=14)
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='k', linewidth=0.5)
ax.axvline(x=0, color='k', linewidth=0.5)

# Panel 2: Flow near equilibria showing spiral behavior
ax = axes[1]

# Integrate from points near E+ to show spiral
perturbations = [
    E_plus + [0.5, 0, 0],
    E_plus + [-0.5, 0, 0],
    E_plus + [0, 0.5, 0],
    E_plus + [0, -0.5, 0],
]

t_short = np.linspace(0, 5, 1000)
for pert in perturbations:
    sol = solve_ivp(zhang_system, (0, 5), pert, args=(a, b, c),
                    t_eval=t_short, method='RK45')
    ax.plot(sol.y[0], sol.y[1], 'b-', linewidth=1, alpha=0.7)

# Mark E+
ax.scatter(*E_plus[:2], color='red', s=150, marker='^', zorder=5, 
           edgecolors='black', linewidth=2, label='E+ (Saddle-Focus)')

ax.set_xlabel('x (Occurrence Risk)', fontsize=12)
ax.set_ylabel('y (Analysis Risk)', fontsize=12)
ax.set_title('Trajectories near E+ (Unstable Spiral)', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

plt.suptitle('Nullcline Analysis - Zhang Financial Risk Model', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('figures/zhang_nullclines.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/zhang_nullclines.png")

# ============================================================
# Figure 4: Time Series
# ============================================================
print("\nGenerating time series plot...")
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

sol_ts = solve_ivp(zhang_system, (0, 50), [1.0, 1.0, 1.0], args=(a, b, c),
                   t_eval=np.linspace(0, 50, 5000), method='RK45')

labels = ['x (Occurrence Risk)', 'y (Analysis Risk)', 'z (Control Risk)']
colors = ['blue', 'green', 'red']

for i, (ax, label, col) in enumerate(zip(axes, labels, colors)):
    ax.plot(sol_ts.t, sol_ts.y[i], color=col, linewidth=0.5)
    ax.set_ylabel(label, fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Mark equilibrium levels
    ax.axhline(y=E_plus[i], color='gray', linestyle='--', alpha=0.5, 
               label=f'E+ level: {E_plus[i]:.2f}')
    ax.legend(loc='upper right')

axes[-1].set_xlabel('Time', fontsize=12)
axes[0].set_title(f'Zhang Financial Risk Model - Time Series (a={a}, b={b:.2f}, c={c})', fontsize=14)

plt.tight_layout()
plt.savefig('figures/zhang_time_series.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/zhang_time_series.png")

# ============================================================
# Figure 5: Sensitivity to Initial Conditions (Chaos Demo)
# ============================================================
print("\nGenerating sensitivity analysis (chaos demonstration)...")
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Two very close initial conditions
ic1 = [1.0, 1.0, 1.0]
ic2 = [1.0 + 1e-10, 1.0, 1.0]  # Tiny perturbation!

t_chaos = np.linspace(0, 50, 10000)
sol1 = solve_ivp(zhang_system, (0, 50), ic1, args=(a, b, c), t_eval=t_chaos, method='RK45')
sol2 = solve_ivp(zhang_system, (0, 50), ic2, args=(a, b, c), t_eval=t_chaos, method='RK45')

# Plot both x trajectories
ax = axes[0]
ax.plot(sol1.t, sol1.y[0], 'b-', linewidth=0.8, label=f'IC1: x(0)={ic1[0]:.10f}')
ax.plot(sol2.t, sol2.y[0], 'r--', linewidth=0.8, label=f'IC2: x(0)={ic2[0]:.10f}')
ax.set_ylabel('x (Occurrence Risk)', fontsize=12)
ax.set_title('Sensitive Dependence on Initial Conditions (Chaos)', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

# Plot divergence
ax = axes[1]
divergence = np.sqrt((sol1.y[0]-sol2.y[0])**2 + (sol1.y[1]-sol2.y[1])**2 + (sol1.y[2]-sol2.y[2])**2)
ax.semilogy(sol1.t, divergence, 'k-', linewidth=1)
ax.axhline(y=1e-10, color='green', linestyle='--', label='Initial separation')
ax.set_xlabel('Time', fontsize=12)
ax.set_ylabel('Distance between trajectories (log scale)', fontsize=12)
ax.set_title('Exponential Divergence of Nearby Trajectories', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/zhang_sensitivity.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/zhang_sensitivity.png")

print("\n" + "=" * 60)
print("Phase portrait generation complete!")
print("=" * 60)

plt.show()
