%% Zhang Financial Risk Model - Phase Portraits
% Nonlinear Dynamics & Chaos Project - Week 1, Days 3-4
%
% System:
%   dx/dt = a(y - x) + yz
%   dy/dt = cx - y - xz
%   dz/dt = xy - bz

clear; clc; close all;

%% Parameters
a = 10;
b = 8/3;
c = 28;

fprintf('=== ZHANG FINANCIAL RISK MODEL - PHASE PORTRAITS ===\n');
fprintf('Parameters: a = %.2f, b = %.4f, c = %.2f\n\n', a, b, c);

%% Define the ODE system
zhang_ode = @(t, X) [
    a*(X(2) - X(1)) + X(2)*X(3);    % dx/dt
    c*X(1) - X(2) - X(1)*X(3);       % dy/dt
    X(1)*X(2) - b*X(3)               % dz/dt
];

%% Equilibrium points
E0 = [0; 0; 0];
E_plus = [sqrt(b*(c-1)); sqrt(b*(c-1)); c-1];
E_minus = [-sqrt(b*(c-1)); -sqrt(b*(c-1)); c-1];

fprintf('Equilibria:\n');
fprintf('  E0 = (%.4f, %.4f, %.4f)\n', E0);
fprintf('  E+ = (%.4f, %.4f, %.4f)\n', E_plus);
fprintf('  E- = (%.4f, %.4f, %.4f)\n\n', E_minus);

%% Integrate trajectories from multiple initial conditions
fprintf('Integrating trajectories...\n');

initial_conditions = [
    1.0, 1.0, 1.0;
    0.1, 0.1, 0.1;
    -1.0, -1.0, 1.0;
    10.0, 10.0, 10.0;
    -10.0, -10.0, 10.0;
    5.0, -5.0, 20.0
];

tspan = [0 100];
options = odeset('RelTol', 1e-8, 'AbsTol', 1e-10);

trajectories = cell(size(initial_conditions, 1), 1);
for i = 1:size(initial_conditions, 1)
    [t, X] = ode45(zhang_ode, tspan, initial_conditions(i,:), options);
    trajectories{i} = X;
    fprintf('  IC %d: (%.1f, %.1f, %.1f) - completed\n', i, initial_conditions(i,:));
end

%% Figure 1: 3D Phase Portrait (Butterfly Attractor)
fprintf('\nGenerating 3D phase portrait...\n');

figure('Position', [100, 100, 1000, 800]);

% Plot trajectories (skip transient)
colors = lines(length(trajectories));
for i = 1:length(trajectories)
    X = trajectories{i};
    start_idx = floor(size(X,1) * 0.2);  % Skip first 20%
    plot3(X(start_idx:end,1), X(start_idx:end,2), X(start_idx:end,3), ...
          'Color', [colors(i,:), 0.7], 'LineWidth', 0.3);
    hold on;
end

% Plot equilibria
scatter3(E0(1), E0(2), E0(3), 100, 'g', 'filled', 'MarkerEdgeColor', 'k');
scatter3(E_plus(1), E_plus(2), E_plus(3), 100, 'r', '^', 'filled', 'MarkerEdgeColor', 'k');
scatter3(E_minus(1), E_minus(2), E_minus(3), 100, 'b', 'v', 'filled', 'MarkerEdgeColor', 'k');

xlabel('x (Occurrence Risk)', 'FontSize', 12);
ylabel('y (Analysis Risk)', 'FontSize', 12);
zlabel('z (Control Risk)', 'FontSize', 12);
title(sprintf('Zhang Financial Risk Model - Butterfly Attractor\n(a=%.0f, b=%.2f, c=%.0f)', a, b, c), 'FontSize', 14);
legend('Trajectory', '', '', '', '', '', 'E0 (Saddle)', 'E+ (Saddle-Focus)', 'E- (Saddle-Focus)', ...
       'Location', 'northeast');
grid on;
view(45, 30);

saveas(gcf, 'figures/zhang_3d_attractor_matlab.png');
fprintf('  Saved: figures/zhang_3d_attractor_matlab.png\n');

%% Figure 2: 2D Projections
fprintf('Generating 2D projections...\n');

% Use one long trajectory
[t, X] = ode45(zhang_ode, [0 200], [1, 1, 1], options);
start_idx = floor(length(t) * 0.25);

figure('Position', [100, 100, 1400, 400]);

% x-y projection
subplot(1,3,1);
plot(X(start_idx:end,1), X(start_idx:end,2), 'b-', 'LineWidth', 0.2);
hold on;
scatter(E0(1), E0(2), 80, 'g', 'filled');
scatter(E_plus(1), E_plus(2), 80, 'r', '^', 'filled');
scatter(E_minus(1), E_minus(2), 80, 'b', 'v', 'filled');
xlabel('x (Occurrence Risk)', 'FontSize', 11);
ylabel('y (Analysis Risk)', 'FontSize', 11);
title('x-y Projection', 'FontSize', 12);
grid on; axis equal;

% y-z projection
subplot(1,3,2);
plot(X(start_idx:end,2), X(start_idx:end,3), 'b-', 'LineWidth', 0.2);
hold on;
scatter(E0(2), E0(3), 80, 'g', 'filled');
scatter(E_plus(2), E_plus(3), 80, 'r', '^', 'filled');
scatter(E_minus(2), E_minus(3), 80, 'b', 'v', 'filled');
xlabel('y (Analysis Risk)', 'FontSize', 11);
ylabel('z (Control Risk)', 'FontSize', 11);
title('y-z Projection', 'FontSize', 12);
grid on;

% x-z projection
subplot(1,3,3);
plot(X(start_idx:end,1), X(start_idx:end,3), 'b-', 'LineWidth', 0.2);
hold on;
scatter(E0(1), E0(3), 80, 'g', 'filled');
scatter(E_plus(1), E_plus(3), 80, 'r', '^', 'filled');
scatter(E_minus(1), E_minus(3), 80, 'b', 'v', 'filled');
xlabel('x (Occurrence Risk)', 'FontSize', 11);
ylabel('z (Control Risk)', 'FontSize', 11);
title('x-z Projection', 'FontSize', 12);
grid on;

sgtitle(sprintf('Zhang Financial Risk Model - 2D Projections (a=%.0f, b=%.2f, c=%.0f)', a, b, c), 'FontSize', 14);

saveas(gcf, 'figures/zhang_2d_projections_matlab.png');
fprintf('  Saved: figures/zhang_2d_projections_matlab.png\n');

%% Figure 3: Time Series
fprintf('Generating time series...\n');

figure('Position', [100, 100, 1200, 800]);

[t, X] = ode45(zhang_ode, [0 50], [1, 1, 1], options);

labels = {'x (Occurrence Risk)', 'y (Analysis Risk)', 'z (Control Risk)'};
colors = {'b', 'g', 'r'};
eq_levels = [E_plus(1), E_plus(2), E_plus(3)];

for i = 1:3
    subplot(3,1,i);
    plot(t, X(:,i), colors{i}, 'LineWidth', 0.5);
    hold on;
    yline(eq_levels(i), '--', 'Color', [0.5, 0.5, 0.5], 'LineWidth', 1);
    ylabel(labels{i}, 'FontSize', 11);
    grid on;
    legend(labels{i}, sprintf('E+ level: %.2f', eq_levels(i)), 'Location', 'northeast');
end
xlabel('Time', 'FontSize', 11);
sgtitle(sprintf('Zhang Financial Risk Model - Time Series (a=%.0f, b=%.2f, c=%.0f)', a, b, c), 'FontSize', 14);

saveas(gcf, 'figures/zhang_time_series_matlab.png');
fprintf('  Saved: figures/zhang_time_series_matlab.png\n');

%% Figure 4: Sensitive Dependence on Initial Conditions
fprintf('Generating sensitivity analysis...\n');

figure('Position', [100, 100, 1200, 600]);

ic1 = [1.0, 1.0, 1.0];
ic2 = [1.0 + 1e-10, 1.0, 1.0];  % Tiny perturbation

[t1, X1] = ode45(zhang_ode, [0 50], ic1, options);
[t2, X2] = ode45(zhang_ode, [0 50], ic2, options);

% Interpolate to common time grid
t_common = linspace(0, 50, 10000);
X1_interp = interp1(t1, X1, t_common);
X2_interp = interp1(t2, X2, t_common);

subplot(2,1,1);
plot(t_common, X1_interp(:,1), 'b-', 'LineWidth', 0.8);
hold on;
plot(t_common, X2_interp(:,1), 'r--', 'LineWidth', 0.8);
ylabel('x (Occurrence Risk)', 'FontSize', 11);
title('Sensitive Dependence on Initial Conditions (Chaos)', 'FontSize', 12);
legend(sprintf('IC1: x(0)=%.10f', ic1(1)), sprintf('IC2: x(0)=%.10f', ic2(1)));
grid on;

subplot(2,1,2);
divergence = sqrt(sum((X1_interp - X2_interp).^2, 2));
semilogy(t_common, divergence, 'k-', 'LineWidth', 1);
hold on;
yline(1e-10, '--g', 'Initial separation');
xlabel('Time', 'FontSize', 11);
ylabel('Distance (log scale)', 'FontSize', 11);
title('Exponential Divergence of Nearby Trajectories', 'FontSize', 12);
grid on;

saveas(gcf, 'figures/zhang_sensitivity_matlab.png');
fprintf('  Saved: figures/zhang_sensitivity_matlab.png\n');

fprintf('\n=== Phase Portrait Generation Complete! ===\n');
