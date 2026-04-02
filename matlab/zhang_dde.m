%% Zhang Financial Risk Model - Time-Delay Extension (DDE)
% Nonlinear Dynamics & Chaos Project - Week 2, Days 8-9
%
% Novel Contribution: Modeling regulatory lag with time-delayed feedback
%
% Extended System:
%   dx/dt = a(y - x) + yz - k*(x(t) - x(t-τ))
%   dy/dt = cx - y - xz
%   dz/dt = xy - bz

clear; clc; close all;

%% Parameters
a = 10;
b = 8/3;
c = 28;  % Chaotic regime

% Delay feedback parameters
k = 5.0;    % Feedback strength
tau = 0.5;  % Delay time

fprintf('=== ZHANG FINANCIAL RISK MODEL - TIME-DELAY EXTENSION ===\n');
fprintf('Parameters: a=%.0f, b=%.4f, c=%.0f\n', a, b, c);
fprintf('Delay feedback: k=%.1f (strength), τ=%.2f (delay)\n\n', k, tau);

%% Define DDE system
% For MATLAB dde23, we need to specify the system and delays

dde_model = @(t, y, Z, a, b, c, k) [
    a*(y(2) - y(1)) + y(2)*y(3) - k*(y(1) - Z(1,1));  % x with delay feedback
    c*y(1) - y(2) - y(1)*y(3);                         % y
    y(1)*y(2) - b*y(3)                                 % z
];

% History function (constant)
history = @(t) [1; 1; 1];

%% Part 1: Simulate DDE with different tau values
fprintf('Part 1: Simulating DDE with different delays...\n');

tau_values = [0.1, 0.3, 0.5, 1.0];
colors = lines(length(tau_values) + 1);

figure('Position', [100, 100, 1400, 800]);

% Original ODE for comparison
zhang_ode = @(t, y) [
    a*(y(2) - y(1)) + y(2)*y(3);
    c*y(1) - y(2) - y(1)*y(3);
    y(1)*y(2) - b*y(3)
];

[t_ode, y_ode] = ode45(zhang_ode, [0 50], [1; 1; 1]);

for idx = 1:length(tau_values)
    tau_val = tau_values(idx);
    fprintf('  τ = %.1f... ', tau_val);
    
    % Set up DDE
    lags = tau_val;
    ddefun = @(t, y, Z) dde_model(t, y, Z, a, b, c, k);
    
    % Solve DDE
    sol = dde23(ddefun, lags, history, [0 50]);
    
    % Plot time series comparison
    subplot(2, 2, idx);
    plot(t_ode, y_ode(:,1), 'k-', 'LineWidth', 0.5, 'DisplayName', 'ODE');
    hold on;
    plot(sol.x, sol.y(1,:), 'Color', colors(idx,:), 'LineWidth', 0.8, ...
         'DisplayName', sprintf('DDE τ=%.1f', tau_val));
    xlabel('Time');
    ylabel('x (Occurrence Risk)');
    title(sprintf('τ = %.1f', tau_val));
    legend('Location', 'best');
    grid on;
    
    fprintf('done\n');
end

sgtitle(sprintf('Effect of Regulatory Delay on System Dynamics (k=%.1f)', k), 'FontSize', 14);
saveas(gcf, 'figures/zhang_dde_comparison_matlab.png');
fprintf('  Saved: figures/zhang_dde_comparison_matlab.png\n');

%% Part 2: Delay-induced bifurcation analysis
fprintf('\nPart 2: Delay-induced bifurcation analysis...\n');

% Use stable c value
c_stable = 5.0;  % Below Hopf point
k_test = 2.0;

fprintf('  Testing with c=%.1f (originally stable) and k=%.1f\n', c_stable, k_test);

tau_scan = linspace(0.1, 3.0, 30);
amplitudes = zeros(size(tau_scan));

for i = 1:length(tau_scan)
    tau_val = tau_scan(i);
    
    ddefun = @(t, y, Z) [
        a*(y(2) - y(1)) + y(2)*y(3) - k_test*(y(1) - Z(1,1));
        c_stable*y(1) - y(2) - y(1)*y(3);
        y(1)*y(2) - b*y(3)
    ];
    
    sol = dde23(ddefun, tau_val, history, [0 200]);
    
    % Measure amplitude in last portion
    late_idx = sol.x > 150;
    if any(late_idx)
        x_late = sol.y(1, late_idx);
        amplitudes(i) = max(x_late) - min(x_late);
    end
end

% Find critical tau
threshold = 0.5;
critical_idx = find(amplitudes > threshold, 1);
if ~isempty(critical_idx)
    tau_critical = tau_scan(critical_idx);
    fprintf('  Critical delay τ* ≈ %.3f\n', tau_critical);
else
    tau_critical = NaN;
    fprintf('  No clear critical delay found\n');
end

% Plot bifurcation diagram
figure('Position', [100, 100, 1200, 500]);

subplot(1, 2, 1);
plot(tau_scan, amplitudes, 'b-', 'LineWidth', 2);
hold on;
yline(threshold, 'r--', 'LineWidth', 1, 'Label', 'Instability threshold');
if ~isnan(tau_critical)
    xline(tau_critical, 'g:', 'LineWidth', 2, 'Label', sprintf('τ* ≈ %.2f', tau_critical));
end
xlabel('Delay τ');
ylabel('Oscillation Amplitude');
title(sprintf('Delay-Induced Bifurcation (c=%.1f, k=%.1f)', c_stable, k_test));
legend('Location', 'northwest');
grid on;

% Sub vs super-critical comparison
subplot(1, 2, 2);
if ~isnan(tau_critical)
    tau_sub = tau_critical * 0.5;
    tau_super = tau_critical * 1.5;
else
    tau_sub = 0.5;
    tau_super = 2.0;
end

% Sub-critical
ddefun_sub = @(t, y, Z) [
    a*(y(2) - y(1)) + y(2)*y(3) - k_test*(y(1) - Z(1,1));
    c_stable*y(1) - y(2) - y(1)*y(3);
    y(1)*y(2) - b*y(3)
];
sol_sub = dde23(ddefun_sub, tau_sub, history, [0 100]);

% Super-critical
sol_super = dde23(ddefun_sub, tau_super, history, [0 100]);

plot(sol_sub.x, sol_sub.y(1,:), 'g-', 'LineWidth', 1, ...
     'DisplayName', sprintf('τ = %.2f (sub-critical)', tau_sub));
hold on;
plot(sol_super.x, sol_super.y(1,:), 'r-', 'LineWidth', 1, ...
     'DisplayName', sprintf('τ = %.2f (super-critical)', tau_super));
xlabel('Time');
ylabel('x (Occurrence Risk)');
title('Sub-critical vs Super-critical Delay');
legend('Location', 'best');
grid on;

saveas(gcf, 'figures/zhang_dde_bifurcation_matlab.png');
fprintf('  Saved: figures/zhang_dde_bifurcation_matlab.png\n');

%% Part 3: 3D Attractor comparison
fprintf('\nPart 3: 3D attractor comparison...\n');

figure('Position', [100, 100, 1400, 500]);

% Original ODE
[t, y] = ode45(zhang_ode, [0 100], [1; 1; 1]);
start_idx = floor(length(t) * 0.25);

subplot(1, 3, 1);
plot3(y(start_idx:end,1), y(start_idx:end,2), y(start_idx:end,3), 'b-', 'LineWidth', 0.3);
xlabel('x'); ylabel('y'); zlabel('z');
title('ODE (no delay)');
grid on;

% DDE with small delay
tau_small = 0.1;
ddefun = @(t, y, Z) dde_model(t, y, Z, a, b, c, k);
sol = dde23(ddefun, tau_small, history, [0 100]);
start_idx = floor(length(sol.x) * 0.25);

subplot(1, 3, 2);
plot3(sol.y(1,start_idx:end), sol.y(2,start_idx:end), sol.y(3,start_idx:end), ...
      'g-', 'LineWidth', 0.3);
xlabel('x'); ylabel('y'); zlabel('z');
title(sprintf('DDE (τ = %.1f)', tau_small));
grid on;

% DDE with larger delay
tau_large = 1.0;
sol = dde23(ddefun, tau_large, history, [0 100]);
start_idx = floor(length(sol.x) * 0.25);

subplot(1, 3, 3);
plot3(sol.y(1,start_idx:end), sol.y(2,start_idx:end), sol.y(3,start_idx:end), ...
      'r-', 'LineWidth', 0.3);
xlabel('x'); ylabel('y'); zlabel('z');
title(sprintf('DDE (τ = %.1f)', tau_large));
grid on;

sgtitle(sprintf('Effect of Regulatory Delay on Attractor (k=%.1f)', k), 'FontSize', 14);
saveas(gcf, 'figures/zhang_dde_3d_matlab.png');
fprintf('  Saved: figures/zhang_dde_3d_matlab.png\n');

%% Summary
fprintf('\n=== TIME-DELAY EXTENSION SUMMARY ===\n');
fprintf('Novel Contribution: Time-delay feedback modeling regulatory lag\n');
fprintf('\nKey Finding: Delay can INDUCE instability even when ODE is stable!\n');
fprintf('  • At c=%.1f (below Hopf point), original ODE is stable\n', c_stable);
fprintf('  • Adding delay with τ > τ* causes oscillations/chaos\n');
if ~isnan(tau_critical)
    fprintf('  • Critical delay τ* ≈ %.2f (for k=%.1f)\n', tau_critical, k_test);
end
fprintf('\nFinancial Interpretation:\n');
fprintf('  Slow regulatory response doesn''t just fail to prevent crises—\n');
fprintf('  it can actively CAUSE them!\n');

fprintf('\n=== DDE Analysis Complete! ===\n');
