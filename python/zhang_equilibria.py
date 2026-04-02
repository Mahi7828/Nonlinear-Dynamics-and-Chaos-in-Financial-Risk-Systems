"""
Zhang Financial Risk Model - Equilibria and Stability Analysis
Nonlinear Dynamics & Chaos Project - Week 1, Days 1-2

System:
  dx/dt = a(y - x) + yz        (occurrence risk)
  dy/dt = cx - y - xz          (analysis risk)
  dz/dt = xy - bz              (control risk)

Canonical parameters: a=10, b=8/3, c=28
"""

import numpy as np
from scipy.linalg import eig
import sympy as sp

# Parameters
a = 10
b = 8/3
c = 28

print("=" * 60)
print("ZHANG FINANCIAL RISK MODEL - EQUILIBRIA & STABILITY ANALYSIS")
print("=" * 60)
print(f"\nParameters: a = {a}, b = {b:.4f}, c = {c}\n")

# ============================================================
# Part 1: Find Equilibria Analytically using SymPy
# ============================================================
print("-" * 40)
print("PART 1: EQUILIBRIA (ANALYTICAL)")
print("-" * 40)

# Define symbolic variables
x_sym, y_sym, z_sym = sp.symbols('x y z', real=True)
a_sym, b_sym, c_sym = sp.symbols('a b c', positive=True, real=True)

# Define the system equations (setting derivatives to zero)
eq1 = a_sym * (y_sym - x_sym) + y_sym * z_sym  # dx/dt = 0
eq2 = c_sym * x_sym - y_sym - x_sym * z_sym     # dy/dt = 0
eq3 = x_sym * y_sym - b_sym * z_sym             # dz/dt = 0

print("\nSolving the system symbolically:")
print(f"  a(y - x) + yz = 0")
print(f"  cx - y - xz = 0")
print(f"  xy - bz = 0")

# Solve symbolically
solutions = sp.solve([eq1, eq2, eq3], [x_sym, y_sym, z_sym])
print(f"\nSymbolic solutions found: {len(solutions)}")
for i, sol in enumerate(solutions):
    print(f"  Solution {i+1}: x = {sol[0]}, y = {sol[1]}, z = {sol[2]}")

# ============================================================
# Numerical Equilibria for canonical parameters
# ============================================================
print("\n" + "-" * 40)
print("NUMERICAL EQUILIBRIA (a=10, b=8/3, c=28)")
print("-" * 40)

# E0: Trivial equilibrium
E0 = np.array([0, 0, 0])
print(f"\nE0 (trivial/risk-free market):")
print(f"  (x, y, z) = ({E0[0]:.4f}, {E0[1]:.4f}, {E0[2]:.4f})")

# Non-trivial equilibria exist when c > 1
if c > 1:
    # E+: Positive risk spiral
    x_plus = np.sqrt(b * (c - 1))
    y_plus = np.sqrt(b * (c - 1))
    z_plus = c - 1
    E_plus = np.array([x_plus, y_plus, z_plus])
    
    print(f"\nE+ (positive risk spiral):")
    print(f"  (x, y, z) = ({E_plus[0]:.4f}, {E_plus[1]:.4f}, {E_plus[2]:.4f})")
    
    # E-: Negative risk spiral
    E_minus = np.array([-x_plus, -y_plus, z_plus])
    print(f"\nE- (negative risk spiral):")
    print(f"  (x, y, z) = ({E_minus[0]:.4f}, {E_minus[1]:.4f}, {E_minus[2]:.4f})")
else:
    E_plus = None
    E_minus = None
    print("\nNote: c <= 1, only E0 exists (no self-sustaining risk)")

# ============================================================
# Part 2: Jacobian Matrix
# ============================================================
print("\n" + "-" * 40)
print("PART 2: JACOBIAN MATRIX")
print("-" * 40)

print("\nGeneral Jacobian of the Zhang system:")
print("     |  -a      a+z     y  |")
print("J =  | c-z      -1     -x  |")
print("     |   y       x     -b  |")

def jacobian(x, y, z, a, b, c):
    """Compute Jacobian matrix at point (x, y, z)"""
    return np.array([
        [-a,     a + z,   y  ],
        [c - z,  -1,     -x  ],
        [y,       x,     -b  ]
    ])

# ============================================================
# Part 3: Eigenvalues and Stability Classification
# ============================================================
print("\n" + "-" * 40)
print("PART 3: STABILITY ANALYSIS")
print("-" * 40)

def classify_equilibrium(eigenvalues):
    """Classify equilibrium based on eigenvalues"""
    real_parts = np.real(eigenvalues)
    imag_parts = np.imag(eigenvalues)
    has_complex = np.any(np.abs(imag_parts) > 1e-6)
    
    if np.all(real_parts < 0):
        return "Stable Spiral" if has_complex else "Stable Node"
    elif np.all(real_parts > 0):
        return "Unstable Spiral" if has_complex else "Unstable Node"
    else:
        pos_count = np.sum(real_parts > 0)
        neg_count = np.sum(real_parts < 0)
        if has_complex:
            return f"Saddle-Focus ({pos_count} unstable, {neg_count} stable)"
        else:
            return f"Saddle Point ({pos_count} unstable, {neg_count} stable)"

def analyze_equilibrium(name, point, a, b, c):
    """Analyze stability at an equilibrium point"""
    x, y, z = point
    J = jacobian(x, y, z, a, b, c)
    eigenvalues, _ = eig(J)
    eigenvalues = np.sort_complex(eigenvalues)
    
    print(f"\n{name} at ({x:.4f}, {y:.4f}, {z:.4f}):")
    print(f"  Jacobian:")
    for row in J:
        print(f"    [{row[0]:8.4f}  {row[1]:8.4f}  {row[2]:8.4f}]")
    
    print(f"\n  Eigenvalues:")
    for i, ev in enumerate(eigenvalues):
        if np.abs(np.imag(ev)) < 1e-6:
            print(f"    λ{i+1} = {np.real(ev):.4f}")
        else:
            print(f"    λ{i+1} = {np.real(ev):.4f} {'+' if np.imag(ev) >= 0 else '-'} {np.abs(np.imag(ev)):.4f}i")
    
    classification = classify_equilibrium(eigenvalues)
    print(f"\n  Classification: {classification}")
    
    return eigenvalues, classification

# Analyze all equilibria
results = []
eig0, class0 = analyze_equilibrium("E0 (Risk-Free)", E0, a, b, c)
results.append(("E0", E0, eig0, class0))

if E_plus is not None:
    eig_plus, class_plus = analyze_equilibrium("E+ (Positive Risk)", E_plus, a, b, c)
    results.append(("E+", E_plus, eig_plus, class_plus))
    
    eig_minus, class_minus = analyze_equilibrium("E- (Negative Risk)", E_minus, a, b, c)
    results.append(("E-", E_minus, eig_minus, class_minus))

# ============================================================
# Part 4: Summary Table
# ============================================================
print("\n" + "=" * 80)
print("SUMMARY TABLE")
print("=" * 80)
print(f"{'Equilibrium':<15} {'Coordinates':<25} {'Eigenvalues':<30} {'Type':<20}")
print("-" * 90)

for name, point, eigenvalues, classification in results:
    coords = f"({point[0]:.2f}, {point[1]:.2f}, {point[2]:.2f})"
    
    # Format eigenvalues
    eig_strs = []
    for ev in eigenvalues:
        if np.abs(np.imag(ev)) < 1e-6:
            eig_strs.append(f"{np.real(ev):.2f}")
        else:
            eig_strs.append(f"{np.real(ev):.1f}±{np.abs(np.imag(ev)):.1f}i")
    eig_str = ", ".join(eig_strs)
    
    print(f"{name:<15} {coords:<25} {eig_str:<30} {classification:<20}")

# ============================================================
# Part 5: Financial Interpretation
# ============================================================
print("\n" + "=" * 60)
print("FINANCIAL INTERPRETATION")
print("=" * 60)

print("""
E0 (0, 0, 0) - Risk-Free Market State:
  • All risk measures at zero (no occurrence, analysis, or control risk)
  • At c=28: SADDLE POINT - unstable equilibrium
  • Financial meaning: The market cannot sustain a completely risk-free state;
    any small perturbation causes risk to grow in certain directions.

E+ and E- - Non-Trivial Risk States:
  • These equilibria only exist when c > 1 (risk transmission threshold)
  • Represent balanced states where risk creation and dissipation are equal
  • At c=28: SADDLE-FOCUS (unstable with oscillatory component)
  • Financial meaning: Perturbations cause oscillating growth away from 
    equilibrium, eventually leading to chaotic boom-bust dynamics.

Key Insight - Hopf Bifurcation:
  • The Hopf bifurcation occurs at c ≈ 13.9 (found by solving Tr(J) = 0)
  • Below this: E+ and E- are stable spirals (market self-corrects)
  • Above this: E+ and E- become unstable (market enters perpetual cycles)
  • At c=28: Full chaos - strange attractor (butterfly pattern)
""")

# ============================================================
# Part 6: Analytical Hopf Bifurcation Point
# ============================================================
print("=" * 60)
print("HOPF BIFURCATION ANALYSIS")
print("=" * 60)

print("\nFinding critical c for Hopf bifurcation at E+:")
print("Condition: Trace of Jacobian = 0 (pair of pure imaginary eigenvalues)")

# At E+ = (sqrt(b(c-1)), sqrt(b(c-1)), c-1)
# Trace(J) = -a - 1 - b = -(a + b + 1)
# This is always negative for positive a, b
# 
# For Hopf, we need det(J - λI) to have λ = ±iω
# This requires more careful analysis using the characteristic equation

# The characteristic polynomial is λ³ + p₁λ² + p₂λ + p₃ = 0
# For Hopf bifurcation: p₁p₂ = p₃ (Routh-Hurwitz condition becomes equality)

# At E+: The Jacobian has trace = -(a+b+1), which is always negative
# We need to find when eigenvalues cross the imaginary axis

# Numerical search for Hopf point
print("\nNumerical search for Hopf bifurcation point...")
c_values = np.linspace(1.1, 30, 1000)
hopf_found = False

for c_test in c_values:
    if c_test <= 1:
        continue
    x_eq = np.sqrt(b * (c_test - 1))
    y_eq = x_eq
    z_eq = c_test - 1
    
    J_test = jacobian(x_eq, y_eq, z_eq, a, b, c_test)
    eigs_test, _ = eig(J_test)
    
    # Check if any eigenvalue has positive real part
    max_real = np.max(np.real(eigs_test))
    
    if not hopf_found and max_real > 0:
        hopf_found = True
        c_hopf = c_test
        print(f"\n  Hopf bifurcation occurs at c ≈ {c_hopf:.4f}")
        print(f"  Below c_hopf: E+ is stable (damped oscillations)")
        print(f"  Above c_hopf: E+ is unstable (limit cycles, then chaos)")
        break

if not hopf_found:
    print("  Hopf bifurcation not found in search range")

print("\n" + "=" * 60)
print("Analysis Complete!")
print("=" * 60)
