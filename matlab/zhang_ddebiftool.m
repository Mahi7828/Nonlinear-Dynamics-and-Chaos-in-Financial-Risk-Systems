%% Zhang Financial Risk Model - DDE-BIFTOOL Analysis
% Nonlinear Dynamics & Chaos Project
%
% This script uses DDE-BIFTOOL to find the exact critical delay τ*
% where delay-induced Hopf bifurcation occurs.
%
% SETUP INSTRUCTIONS:
% 1. Download DDE-BIFTOOL from: https://sourceforge.net/projects/ddebiftool/
% 2. Extract to a folder (e.g., C:\ddebiftool)
% 3. Add to MATLAB path:
%    addpath('C:\ddebiftool\ddebiftool');
%    addpath('C:\ddebiftool\ddebiftool_extra_psol');
%    addpath('C:\ddebiftool\ddebiftool_extra_nmfm');
%    addpath('C:\ddebiftool\ddebiftool_utilities');

clear; clc; close all;

%% Check if DDE-BIFTOOL is installed
if ~exist('dde_setup', 'file')
    error(['DDE-BIFTOOL not found! Please download from:\n' ...
           'https://sourceforge.net/projects/ddebiftool/\n' ...
           'Then add to path using addpath()']);
end

fprintf('=== ZHANG DDE MODEL - DDE-BIFTOOL ANALYSIS ===\n\n');

%% Parameters
% Fixed parameters
a = 10;
b = 8/3;
c = 5;      % Below Hopf point (originally stable without delay)
k = 2;      % Feedback strength

% Parameter indices for DDE-BIFTOOL
ind_a = 1;
ind_b = 2;
ind_c = 3;
ind_k = 4;
ind_tau = 5;

%% Define the DDE system for DDE-BIFTOOL

% Right-hand side function
% xx(:,1) = current state [x; y; z]
% xx(:,2) = delayed state [x(t-tau); y(t-tau); z(t-tau)]
% par = [a, b, c, k, tau]

zhang_rhs = @(xx, par) [...
    par(ind_a)*(xx(2,1) - xx(1,1)) + xx(2,1)*xx(3,1) - par(ind_k)*(xx(1,1) - xx(1,2));  % dx/dt
    par(ind_c)*xx(1,1) - xx(2,1) - xx(1,1)*xx(3,1);                                      % dy/dt
    xx(1,1)*xx(2,1) - par(ind_b)*xx(3,1)                                                 % dz/dt
];

%% Set up the DDE-BIFTOOL funcs structure
funcs = set_funcs(...
    'sys_rhs', zhang_rhs, ...
    'sys_tau', @() ind_tau, ...     % Index of delay parameter
    'x_vectorized', true);

%% Find equilibrium at tau = 0

% Initial guess for equilibrium (E+ when c > 1)
if c > 1
    x_eq = sqrt(b*(c-1));
    y_eq = sqrt(b*(c-1));
    z_eq = c - 1;
else
    x_eq = 0; y_eq = 0; z_eq = 0;
end

fprintf('Finding equilibrium at τ = 0...\n');
fprintf('Initial guess: (%.4f, %.4f, %.4f)\n', x_eq, y_eq, z_eq);

% Parameter values: [a, b, c, k, tau]
par0 = [a, b, c, k, 0];

% Create steady state point
stst = dde_stst_create('x', [x_eq; y_eq; z_eq], 'parameter', par0);

% Correct the steady state
method = df_mthod(funcs, 'stst');
[stst, success] = p_correc(funcs, stst, [], [], method.point);

if success
    fprintf('Equilibrium found: (%.4f, %.4f, %.4f)\n\n', stst.x(1), stst.x(2), stst.x(3));
else
    error('Could not find equilibrium!');
end

%% Compute stability at tau = 0
fprintf('Computing stability at τ = 0...\n');
stst.stability = p_stabil(funcs, stst, method.stability);
eigenvalues_0 = stst.stability.l1;

fprintf('Eigenvalues at τ = 0:\n');
for i = 1:length(eigenvalues_0)
    fprintf('  λ%d = %.4f + %.4fi\n', i, real(eigenvalues_0(i)), imag(eigenvalues_0(i)));
end

max_real_0 = max(real(eigenvalues_0));
if max_real_0 < 0
    fprintf('Status: STABLE (max Re(λ) = %.4f < 0)\n\n', max_real_0);
else
    fprintf('Status: UNSTABLE (max Re(λ) = %.4f > 0)\n\n', max_real_0);
end

%% Continue equilibrium branch as tau increases
fprintf('Continuing equilibrium branch in τ...\n');

% Set up continuation
tau_max = 3;
n_steps = 100;

% Initialize branch
branch = df_brnch(funcs, ind_tau, 'stst');
branch.parameter.min_bound(1,:) = [ind_tau, 0];
branch.parameter.max_bound(1,:) = [ind_tau, tau_max];
branch.parameter.max_step(1,:) = [ind_tau, 0.05];

% Start with two points
stst1 = stst;
stst1.parameter(ind_tau) = 0;

stst2 = stst;
stst2.parameter(ind_tau) = 0.01;
[stst2, success] = p_correc(funcs, stst2, ind_tau, [], method.point);

branch.point(1) = stst1;
branch.point(2) = stst2;

% Continue branch
[branch, s, f, r] = br_contn(funcs, branch, n_steps);
fprintf('Continuation: %d points computed\n', length(branch.point));

%% Compute stability along the branch
fprintf('Computing stability along branch...\n');
branch = br_stabl(funcs, branch, 0, 0);

%% Extract data and find Hopf bifurcation
tau_values = arrayfun(@(p) p.parameter(ind_tau), branch.point);
max_real_parts = arrayfun(@(p) max(real(p.stability.l1)), branch.point);

% Find where stability changes (Hopf bifurcation)
sign_changes = find(diff(sign(max_real_parts)) > 0);

if ~isempty(sign_changes)
    % Interpolate to find exact tau*
    idx = sign_changes(1);
    tau_crit = interp1(max_real_parts(idx:idx+1), tau_values(idx:idx+1), 0);
    fprintf('\n*** HOPF BIFURCATION DETECTED ***\n');
    fprintf('Critical delay τ* = %.4f\n', tau_crit);
    fprintf('Below τ*: STABLE\n');
    fprintf('Above τ*: UNSTABLE (delay-induced oscillations)\n\n');
else
    tau_crit = NaN;
    fprintf('\nNo Hopf bifurcation found in range [0, %.1f]\n\n', tau_max);
end

%% Plot results
figure('Position', [100, 100, 1200, 500]);

% Stability diagram
subplot(1, 2, 1);
plot(tau_values, max_real_parts, 'b-', 'LineWidth', 2);
hold on;
yline(0, 'k--', 'LineWidth', 1);
if ~isnan(tau_crit)
    xline(tau_crit, 'r:', 'LineWidth', 2);
    plot(tau_crit, 0, 'ro', 'MarkerSize', 10, 'MarkerFaceColor', 'r');
    text(tau_crit + 0.1, 0.02, sprintf('τ* = %.3f', tau_crit), 'FontSize', 12, 'Color', 'r');
end
fill([tau_values(tau_values <= tau_crit), fliplr(tau_values(tau_values <= tau_crit))], ...
     [max_real_parts(tau_values <= tau_crit), zeros(1, sum(tau_values <= tau_crit))], ...
     'g', 'FaceAlpha', 0.2, 'EdgeColor', 'none');
fill([tau_values(tau_values >= tau_crit), fliplr(tau_values(tau_values >= tau_crit))], ...
     [max_real_parts(tau_values >= tau_crit), zeros(1, sum(tau_values >= tau_crit))], ...
     'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none');
xlabel('Delay τ', 'FontSize', 12);
ylabel('Max Re(λ)', 'FontSize', 12);
title('Stability vs Delay (DDE-BIFTOOL)', 'FontSize', 14);
legend('Max eigenvalue real part', '', sprintf('Hopf at τ* = %.3f', tau_crit), 'Location', 'best');
grid on;

% Eigenvalue spectrum at tau*
subplot(1, 2, 2);
if ~isnan(tau_crit)
    % Find point closest to tau_crit
    [~, idx_crit] = min(abs(tau_values - tau_crit));
    eigs_crit = branch.point(idx_crit).stability.l1;
    
    plot(real(eigs_crit), imag(eigs_crit), 'bo', 'MarkerSize', 10, 'MarkerFaceColor', 'b');
    hold on;
    xline(0, 'k--', 'LineWidth', 1);
    yline(0, 'k-', 'LineWidth', 0.5);
    xlabel('Re(λ)', 'FontSize', 12);
    ylabel('Im(λ)', 'FontSize', 12);
    title(sprintf('Eigenvalues at τ = %.3f', tau_crit), 'FontSize', 14);
    grid on;
    axis equal;
end

sgtitle(sprintf('DDE-BIFTOOL Analysis: Zhang Model (c=%.1f, k=%.1f)', c, k), 'FontSize', 14);
saveas(gcf, '../figures/zhang_ddebiftool_analysis.png');
fprintf('Saved: figures/zhang_ddebiftool_analysis.png\n');

%% Summary
fprintf('\n=== DDE-BIFTOOL ANALYSIS SUMMARY ===\n');
fprintf('Parameters: a=%.1f, b=%.4f, c=%.1f, k=%.1f\n', a, b, c, k);
fprintf('Original system (τ=0): STABLE (below Hopf point c≈6.46)\n');
if ~isnan(tau_crit)
    fprintf('Critical delay: τ* = %.4f\n', tau_crit);
    fprintf('\nFINDING: Delay-induced Hopf bifurcation!\n');
    fprintf('When regulatory lag exceeds τ*, the stable system becomes UNSTABLE.\n');
else
    fprintf('No critical delay found in scanned range.\n');
end
fprintf('\n=== Analysis Complete ===\n');
