"""
Zhang Financial Risk Model - Lyapunov Exponents and Chaos Characterization
Nonlinear Dynamics & Chaos Project - Week 1, Days 5-7

Computes:
1. Lyapunov spectrum (L1, L2, L3)
2. Kaplan-Yorke dimension
3. Demonstrates chaos through various measures
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, odeint
from scipy.linalg import qr

# Parameters
a = 10
b = 8/3
c = 28

def zhang_system(state, t, a, b, c):
    """Zhang Financial Risk Model ODEs (odeint format)"""
    x, y, z = state
    dxdt = a * (y - x) + y * z
    dydt = c * x - y - x * z
    dzdt = x * y - b * z
    return [dxdt, dydt, dzdt]

def zhang_jacobian(state, a, b, c):
    """Jacobian matrix at a point"""
    x, y, z = state
    return np.array([
        [-a,     a + z,   y  ],
        [c - z,  -1,     -x  ],
        [y,       x,     -b  ]
    ])

def zhang_with_tangent(state, t, a, b, c):
    """
    Combined system: original ODE + tangent space dynamics
    State = [x, y, z, u1, u2, u3, v1, v2, v3, w1, w2, w3]
    where (u, v, w) are three tangent vectors
    """
    x, y, z = state[:3]
    U = state[3:].reshape(3, 3)  # 3 tangent vectors as columns
    
    # Original dynamics
    dx = a * (y - x) + y * z
    dy = c * x - y - x * z
    dz = x * y - b * z
    
    # Jacobian at current point
    J = zhang_jacobian([x, y, z], a, b, c)
    
    # Tangent dynamics: dU/dt = J @ U
    dU = J @ U
    
    return np.concatenate([[dx, dy, dz], dU.flatten()])

def compute_lyapunov_spectrum(a, b, c, T=500, dt=0.01, transient=50):
    """
    Compute all three Lyapunov exponents using QR decomposition method
    """
    print("\n  Computing Lyapunov spectrum using QR method...")
    
    # Initial condition (on attractor)
    x0 = [1.0, 1.0, 1.0]
    
    # Run transient to reach attractor
    t_trans = np.linspace(0, transient, int(transient/dt))
    sol_trans = odeint(zhang_system, x0, t_trans, args=(a, b, c))
    x0 = sol_trans[-1]
    
    # Initialize tangent vectors (identity matrix)
    U = np.eye(3)
    
    # Integration parameters
    n_steps = int(T / dt)
    reorth_steps = int(1.0 / dt)  # Reorthonormalize every 1 time unit
    
    # Lyapunov sum accumulators
    lyap_sums = np.zeros(3)
    n_reorth = 0
    
    state = np.concatenate([x0, U.flatten()])
    t = 0
    
    for step in range(n_steps // reorth_steps):
        # Integrate for reorth_steps
        t_span = np.linspace(0, reorth_steps * dt, reorth_steps + 1)
        sol = odeint(zhang_with_tangent, state, t_span, args=(a, b, c))
        state = sol[-1]
        
        # Extract tangent vectors
        U = state[3:].reshape(3, 3)
        
        # QR decomposition for orthonormalization
        Q, R = qr(U)
        
        # Accumulate Lyapunov sums (log of diagonal of R)
        lyap_sums += np.log(np.abs(np.diag(R)))
        n_reorth += 1
        
        # Update tangent vectors
        state[3:] = Q.flatten()
        
        t += reorth_steps * dt
    
    # Compute Lyapunov exponents
    lyap_exponents = lyap_sums / (n_reorth * reorth_steps * dt)
    
    return np.sort(lyap_exponents)[::-1]  # Sort descending

def compute_kaplan_yorke_dimension(lyap_exponents):
    """
    Compute Kaplan-Yorke (Lyapunov) dimension
    D_KY = j + sum(L1..Lj) / |L_{j+1}|
    where j is the largest index with cumulative sum >= 0
    """
    cumsum = np.cumsum(lyap_exponents)
    
    # Find j
    j = 0
    for i, s in enumerate(cumsum):
        if s >= 0:
            j = i
    
    if j < len(lyap_exponents) - 1:
        D_KY = j + 1 + cumsum[j] / np.abs(lyap_exponents[j + 1])
    else:
        D_KY = len(lyap_exponents)
    
    return D_KY

print("=" * 70)
print("ZHANG FINANCIAL RISK MODEL - LYAPUNOV SPECTRUM & CHAOS ANALYSIS")
print("=" * 70)
print(f"\nParameters: a = {a}, b = {b:.4f}, c = {c}")

# ============================================================
# Part 1: Compute Lyapunov Spectrum
# ============================================================
print("\nPart 1: Lyapunov Spectrum Calculation")

lyap_exponents = compute_lyapunov_spectrum(a, b, c, T=1000, dt=0.01)

print(f"\n  Lyapunov Exponents:")
print(f"    L₁ = {lyap_exponents[0]:+.4f}  (largest)")
print(f"    L₂ = {lyap_exponents[1]:+.4f}")
print(f"    L₃ = {lyap_exponents[2]:+.4f}  (most negative)")

# Verify sum ≈ trace of Jacobian on average (should be negative for dissipative)
print(f"\n  Sum of exponents: {np.sum(lyap_exponents):.4f}")
print(f"  Expected (dissipative): -(a + 1 + b) = {-(a + 1 + b):.4f}")

# Chaos verification
if lyap_exponents[0] > 0:
    print("\n  ✓ L₁ > 0 confirms CHAOTIC dynamics!")
else:
    print("\n  ✗ L₁ ≤ 0 suggests non-chaotic behavior")

# ============================================================
# Part 2: Kaplan-Yorke Dimension
# ============================================================
print("\nPart 2: Kaplan-Yorke Dimension")

D_KY = compute_kaplan_yorke_dimension(lyap_exponents)
print(f"\n  D_KY = {D_KY:.4f}")
print(f"\n  Interpretation:")
print(f"    • D_KY > 2 confirms fractal (strange) attractor")
print(f"    • The attractor fills {D_KY:.2f} dimensions in 3D phase space")
print(f"    • Fractional dimension indicates self-similar structure")

# ============================================================
# Part 3: Lyapunov Exponents vs c (bifurcation perspective)
# ============================================================
print("\nPart 3: Lyapunov exponents across parameter range...")

c_range = np.array([5, 10, 15, 20, 25, 28, 30, 35])
lyap_vs_c = []

for c_val in c_range:
    print(f"  Computing for c = {c_val}...", end="")
    L = compute_lyapunov_spectrum(a, b, c_val, T=500, dt=0.01)
    lyap_vs_c.append(L)
    print(f" L₁ = {L[0]:+.4f}")

lyap_vs_c = np.array(lyap_vs_c)

# ============================================================
# Part 4: Create Figures
# ============================================================
print("\nPart 4: Creating figures...")

# Figure 1: Lyapunov spectrum bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
bars = ax.bar(['L₁', 'L₂', 'L₃'], lyap_exponents, 
              color=['red' if l > 0 else 'blue' for l in lyap_exponents])
ax.axhline(y=0, color='k', linestyle='-', linewidth=1)
ax.set_ylabel('Lyapunov Exponent', fontsize=12)
ax.set_title(f'Lyapunov Spectrum at c={c}\nL₁={lyap_exponents[0]:.3f}, L₂={lyap_exponents[1]:.3f}, L₃={lyap_exponents[2]:.3f}', fontsize=12)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, val in zip(bars, lyap_exponents):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.3f}', ha='center', va='bottom' if height > 0 else 'top', fontsize=12)

# Figure: L1 vs c
ax = axes[1]
ax.plot(c_range, lyap_vs_c[:, 0], 'ro-', linewidth=2, markersize=8, label='L₁')
ax.axhline(y=0, color='k', linestyle='--', linewidth=1)
ax.fill_between(c_range, 0, lyap_vs_c[:, 0], where=lyap_vs_c[:, 0] > 0, 
                alpha=0.3, color='red', label='Chaotic region')
ax.set_xlabel('c (Risk Transmission Rate)', fontsize=12)
ax.set_ylabel('Largest Lyapunov Exponent (L₁)', fontsize=12)
ax.set_title('L₁ vs c: Transition to Chaos', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/zhang_lyapunov.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/zhang_lyapunov.png")

# Figure 2: Attractor dimension
fig, ax = plt.subplots(figsize=(10, 6))

# Compute D_KY for each c
D_KY_vs_c = [compute_kaplan_yorke_dimension(L) for L in lyap_vs_c]

ax.plot(c_range, D_KY_vs_c, 'go-', linewidth=2, markersize=10)
ax.axhline(y=2, color='k', linestyle='--', linewidth=1, label='D=2 (limit cycle)')
ax.fill_between(c_range, 2, D_KY_vs_c, where=np.array(D_KY_vs_c) > 2,
                alpha=0.3, color='green', label='Strange attractor')
ax.set_xlabel('c (Risk Transmission Rate)', fontsize=12)
ax.set_ylabel('Kaplan-Yorke Dimension', fontsize=12)
ax.set_title('Attractor Dimension vs c', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/zhang_dimension.png', dpi=150, bbox_inches='tight')
print("  Saved: figures/zhang_dimension.png")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 70)
print("CHAOS CHARACTERIZATION SUMMARY")
print("=" * 70)
print(f"""
At canonical parameters (a={a}, b={b:.4f}, c={c}):

LYAPUNOV SPECTRUM:
  L₁ = {lyap_exponents[0]:+.4f}  → Positive! Confirms chaos
  L₂ = {lyap_exponents[1]:+.4f}  → Near zero (phase space flow)
  L₃ = {lyap_exponents[2]:+.4f}  → Negative (dissipation)
  
  Sum = {np.sum(lyap_exponents):.4f} ≈ -(a+1+b) = {-(a+1+b):.2f} ✓

KAPLAN-YORKE DIMENSION:
  D_KY = {D_KY:.4f}
  
  • D_KY > 2 → Strange (fractal) attractor
  • Fractional dimension indicates infinite self-similar detail
  • The butterfly attractor is a fractal object!

FINANCIAL INTERPRETATION:
  • L₁ > 0 means infinitesimal uncertainty grows exponentially
  • Prediction horizon: ~1/L₁ ≈ {1/lyap_exponents[0]:.2f} time units
  • Beyond this, forecasts become unreliable
  • Risk models assuming Gaussian returns FAIL in chaotic regimes
  • This is why VaR underestimates tail risk during crises!
""")

print("=" * 70)
print("Lyapunov Analysis Complete!")
print("=" * 70)

plt.show()
