%% Zhang Financial Risk Model - Equilibria and Stability Analysis
% Nonlinear Dynamics & Chaos Project - Week 1, Days 1-2
%
% System:
%   dx/dt = a(y - x) + yz        (occurrence risk)
%   dy/dt = cx - y - xz          (analysis risk)
%   dz/dt = xy - bz              (control risk)
%
% Canonical parameters: a=10, b=8/3, c=28

clear; clc; close all;

%% Parameters
a = 10;
b = 8/3;
c = 28;

fprintf('=== Zhang Financial Risk Model ===\n');
fprintf('Parameters: a = %.2f, b = %.4f, c = %.2f\n\n', a, b, c);

%% Part 1: Find Equilibria Analytically
% Setting dx/dt = dy/dt = dz/dt = 0:
%   a(y - x) + yz = 0  ... (1)
%   cx - y - xz = 0    ... (2)
%   xy - bz = 0        ... (3)
%
% From (3): z = xy/b
% Substituting into (1) and (2), we get:
%   E0 = (0, 0, 0)  - trivial equilibrium
%   E+ = (+sqrt(b(c-1)), +sqrt(b(c-1)), c-1)
%   E- = (-sqrt(b(c-1)), -sqrt(b(c-1)), c-1)
%
% E+ and E- only exist when c > 1

fprintf('--- EQUILIBRIA ---\n\n');

% E0: Trivial equilibrium (risk-free market)
E0 = [0; 0; 0];
fprintf('E0 (trivial/risk-free):\n');
fprintf('  x = %.4f, y = %.4f, z = %.4f\n\n', E0(1), E0(2), E0(3));

% Check if non-trivial equilibria exist
if c > 1
    % E+: Positive risk spiral
    x_plus = sqrt(b*(c-1));
    y_plus = sqrt(b*(c-1));
    z_plus = c - 1;
    E_plus = [x_plus; y_plus; z_plus];
    
    fprintf('E+ (positive risk spiral):\n');
    fprintf('  x = %.4f, y = %.4f, z = %.4f\n\n', E_plus(1), E_plus(2), E_plus(3));
    
    % E-: Negative risk spiral
    x_minus = -sqrt(b*(c-1));
    y_minus = -sqrt(b*(c-1));
    z_minus = c - 1;
    E_minus = [x_minus; y_minus; z_minus];
    
    fprintf('E- (negative risk spiral):\n');
    fprintf('  x = %.4f, y = %.4f, z = %.4f\n\n', E_minus(1), E_minus(2), E_minus(3));
else
    fprintf('Note: c <= 1, so only E0 exists.\n');
    E_plus = [];
    E_minus = [];
end

%% Part 2: Jacobian Matrix
% The Jacobian of the Zhang system is:
%   J = | -a      a+z    y   |
%       | c-z    -1     -x   |
%       |  y      x     -b   |

fprintf('--- JACOBIAN MATRIX ---\n\n');
fprintf('General form:\n');
fprintf('J = | -a      a+z    y   |\n');
fprintf('    | c-z    -1     -x   |\n');
fprintf('    |  y      x     -b   |\n\n');

% Function to compute Jacobian at a point
jacobian = @(x, y, z, a, b, c) [...
    -a,     a+z,   y;
    c-z,   -1,    -x;
    y,      x,    -b];

%% Part 3: Eigenvalues and Stability Classification

fprintf('--- STABILITY ANALYSIS ---\n\n');

% Analyze E0
J0 = jacobian(E0(1), E0(2), E0(3), a, b, c);
eig0 = eig(J0);

fprintf('At E0 = (0, 0, 0):\n');
fprintf('Jacobian:\n');
disp(J0);
fprintf('Eigenvalues:\n');
for i = 1:3
    fprintf('  λ%d = %.4f + %.4fi\n', i, real(eig0(i)), imag(eig0(i)));
end
fprintf('Classification: ');
classify_equilibrium(eig0);
fprintf('\n');

% Analyze E+ if it exists
if ~isempty(E_plus)
    J_plus = jacobian(E_plus(1), E_plus(2), E_plus(3), a, b, c);
    eig_plus = eig(J_plus);
    
    fprintf('At E+ = (%.4f, %.4f, %.4f):\n', E_plus(1), E_plus(2), E_plus(3));
    fprintf('Jacobian:\n');
    disp(J_plus);
    fprintf('Eigenvalues:\n');
    for i = 1:3
        fprintf('  λ%d = %.4f + %.4fi\n', i, real(eig_plus(i)), imag(eig_plus(i)));
    end
    fprintf('Classification: ');
    classify_equilibrium(eig_plus);
    fprintf('\n');
end

% Analyze E- if it exists
if ~isempty(E_minus)
    J_minus = jacobian(E_minus(1), E_minus(2), E_minus(3), a, b, c);
    eig_minus = eig(J_minus);
    
    fprintf('At E- = (%.4f, %.4f, %.4f):\n', E_minus(1), E_minus(2), E_minus(3));
    fprintf('Jacobian:\n');
    disp(J_minus);
    fprintf('Eigenvalues:\n');
    for i = 1:3
        fprintf('  λ%d = %.4f + %.4fi\n', i, real(eig_minus(i)), imag(eig_minus(i)));
    end
    fprintf('Classification: ');
    classify_equilibrium(eig_minus);
    fprintf('\n');
end

%% Part 4: Summary Table
fprintf('\n=== SUMMARY TABLE ===\n\n');
fprintf('%-20s %-30s %-30s %-20s\n', 'Equilibrium', 'Coordinates', 'Eigenvalues', 'Classification');
fprintf('%s\n', repmat('-', 1, 100));

fprintf('%-20s %-30s ', 'E0 (risk-free)', sprintf('(%.2f, %.2f, %.2f)', E0(1), E0(2), E0(3)));
print_eigenvalues(eig0);
fprintf('%-20s\n', get_classification(eig0));

if ~isempty(E_plus)
    fprintf('%-20s %-30s ', 'E+ (positive)', sprintf('(%.2f, %.2f, %.2f)', E_plus(1), E_plus(2), E_plus(3)));
    print_eigenvalues(eig_plus);
    fprintf('%-20s\n', get_classification(eig_plus));
end

if ~isempty(E_minus)
    fprintf('%-20s %-30s ', 'E- (negative)', sprintf('(%.2f, %.2f, %.2f)', E_minus(1), E_minus(2), E_minus(3)));
    print_eigenvalues(eig_minus);
    fprintf('%-20s\n', get_classification(eig_minus));
end

%% Financial Interpretation
fprintf('\n=== FINANCIAL INTERPRETATION ===\n\n');
fprintf('E0 (0,0,0): Risk-free market state. All risk measures at zero.\n');
fprintf('  - At c=28, this is a SADDLE POINT - unstable, market cannot sustain zero risk.\n\n');
fprintf('E+ and E-: Non-trivial risk states representing boom-bust equilibria.\n');
fprintf('  - These exist only when c > 1 (risk transmission exceeds threshold).\n');
fprintf('  - At c=28, both are UNSTABLE SPIRALS - perturbations grow into chaos.\n');
fprintf('  - The system exhibits chaotic oscillations around these unstable spirals,\n');
fprintf('    manifesting as the famous butterfly attractor.\n');

%% Helper Functions
function classify_equilibrium(eigenvalues)
    real_parts = real(eigenvalues);
    imag_parts = imag(eigenvalues);
    has_complex = any(abs(imag_parts) > 1e-6);
    
    if all(real_parts < 0)
        if has_complex
            fprintf('Stable Spiral (damped oscillations)\n');
        else
            fprintf('Stable Node\n');
        end
    elseif all(real_parts > 0)
        if has_complex
            fprintf('Unstable Spiral (growing oscillations)\n');
        else
            fprintf('Unstable Node\n');
        end
    else
        % Mixed signs - saddle type
        pos_count = sum(real_parts > 0);
        neg_count = sum(real_parts < 0);
        if has_complex
            fprintf('Saddle-Focus (%d unstable, %d stable directions)\n', pos_count, neg_count);
        else
            fprintf('Saddle Point (%d unstable, %d stable directions)\n', pos_count, neg_count);
        end
    end
end

function class = get_classification(eigenvalues)
    real_parts = real(eigenvalues);
    imag_parts = imag(eigenvalues);
    has_complex = any(abs(imag_parts) > 1e-6);
    
    if all(real_parts < 0)
        if has_complex
            class = 'Stable Spiral';
        else
            class = 'Stable Node';
        end
    elseif all(real_parts > 0)
        if has_complex
            class = 'Unstable Spiral';
        else
            class = 'Unstable Node';
        end
    else
        if has_complex
            class = 'Saddle-Focus';
        else
            class = 'Saddle Point';
        end
    end
end

function print_eigenvalues(eigenvalues)
    str = '';
    for i = 1:length(eigenvalues)
        if imag(eigenvalues(i)) >= 0
            str = [str, sprintf('%.2f+%.2fi, ', real(eigenvalues(i)), imag(eigenvalues(i)))];
        else
            str = [str, sprintf('%.2f%.2fi, ', real(eigenvalues(i)), imag(eigenvalues(i)))];
        end
    end
    fprintf('%-30s ', str(1:end-2));
end
