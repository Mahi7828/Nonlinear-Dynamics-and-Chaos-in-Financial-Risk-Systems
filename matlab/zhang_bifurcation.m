%% Zhang Financial Risk Model - Bifurcation Analysis
% Nonlinear Dynamics & Chaos Project - Week 1, Days 5-7
%
% Analyzes how system behavior changes as parameter c varies

clear; clc; close all;

%% Parameters
a = 10;
b = 8/3;

fprintf('=== ZHANG FINANCIAL RISK MODEL - BIFURCATION ANALYSIS ===\n');
fprintf('Fixed parameters: a = %.2f, b = %.4f\n', a, b);
fprintf('Varying: c (risk transmission rate)\n\n');

%% Define Jacobian function
jacobian = @(x, y, z, a, b, c) [
    -a,     a+z,   y;
    c-z,   -1,    -x;
    y,      x,    -b
];

%% Part 1: Stability Analysis as c Varies
fprintf('Part 1: Computing stability diagram...\n');

c_values = linspace(0.1, 35, 500);
E0_max_real = zeros(size(c_values));
E_plus_max_real = nan(size(c_values));
hopf_point = NaN;

for i = 1:length(c_values)
    c = c_values(i);
    
    % E0 stability
    J0 = jacobian(0, 0, 0, a, b, c);
    eig0 = eig(J0);
    E0_max_real(i) = max(real(eig0));
    
    % E+ stability (only for c > 1)
    if c > 1
        val = sqrt(b*(c-1));
        J_plus = jacobian(val, val, c-1, a, b, c);
        eig_plus = eig(J_plus);
        E_plus_max_real(i) = max(real(eig_plus));
        
        % Detect Hopf bifurcation
        if isnan(hopf_point) && E_plus_max_real(i) > 0
            hopf_point = c;
        end
    end
end

fprintf('  Hopf bifurcation detected at c ≈ %.4f\n\n', hopf_point);

%% Part 2: Bifurcation Diagram
fprintf('Part 2: Computing bifurcation diagram (this may take a while)...\n');

zhang_ode = @(t, X, c) [
    a*(X(2) - X(1)) + X(2)*X(3);
    c*X(1) - X(2) - X(1)*X(3);
    X(1)*X(2) - b*X(3)
];

c_range = linspace(1.5, 35, 200);
options = odeset('RelTol', 1e-6, 'AbsTol', 1e-8);

bifurc_c = [];
bifurc_x = [];

for c = c_range
    % Initial condition near E+
    ic = [sqrt(b*(c-1)) + 0.1, sqrt(b*(c-1)), c-1];
    
    % Integrate
    [t, X] = ode45(@(t,X) zhang_ode(t,X,c), [0 500], ic, options);
    
    % Use only last portion (after transient)
    x = X(floor(0.8*end):end, 1);
    
    % Find local maxima
    for j = 2:length(x)-1
        if x(j) > x(j-1) && x(j) > x(j+1)
            bifurc_c = [bifurc_c, c];
            bifurc_x = [bifurc_x, x(j)];
        end
    end
end

fprintf('  Bifurcation diagram computed.\n\n');

%% Part 3: Create Figures
fprintf('Part 3: Creating figures...\n');

% Figure 1: Stability and Bifurcation
figure('Position', [100, 100, 1200, 900]);

% Stability diagram
subplot(2,1,1);
plot(c_values, E0_max_real, 'b-', 'LineWidth', 2, 'DisplayName', 'E0 (origin)');
hold on;
plot(c_values, E_plus_max_real, 'r-', 'LineWidth', 2, 'DisplayName', 'E+ (non-trivial)');
yline(0, 'k--', 'LineWidth', 1);
xline(1, 'g:', 'LineWidth', 2, 'DisplayName', 'c=1 (Pitchfork)');
if ~isnan(hopf_point)
    xline(hopf_point, 'Color', [1, 0.5, 0], 'LineStyle', ':', 'LineWidth', 2, ...
          'DisplayName', sprintf('c≈%.2f (Hopf)', hopf_point));
end
fill([c_values, fliplr(c_values)], [zeros(size(c_values))-20, zeros(size(c_values))], ...
     'g', 'FaceAlpha', 0.1, 'EdgeColor', 'none', 'HandleVisibility', 'off');
fill([c_values, fliplr(c_values)], [zeros(size(c_values)), zeros(size(c_values))+15], ...
     'r', 'FaceAlpha', 0.1, 'EdgeColor', 'none', 'HandleVisibility', 'off');
xlim([0, 35]);
ylim([-20, 15]);
xlabel('c (Risk Transmission Rate)', 'FontSize', 12);
ylabel('Max Real Part of Eigenvalues', 'FontSize', 12);
title('Stability Analysis: Eigenvalue Real Parts vs. c', 'FontSize', 14);
legend('Location', 'northeast');
grid on;

% Bifurcation diagram
subplot(2,1,2);
plot(bifurc_c, bifurc_x, 'k.', 'MarkerSize', 0.5);
hold on;
xline(1, 'g:', 'LineWidth', 2, 'DisplayName', 'Pitchfork (c=1)');
if ~isnan(hopf_point)
    xline(hopf_point, 'Color', [1, 0.5, 0], 'LineStyle', ':', 'LineWidth', 2, ...
          'DisplayName', sprintf('Hopf (c≈%.2f)', hopf_point));
end
xline(28, 'r--', 'LineWidth', 1, 'DisplayName', 'Canonical (c=28)');
xlabel('c (Risk Transmission Rate)', 'FontSize', 12);
ylabel('Local Maxima of x', 'FontSize', 12);
title('Bifurcation Diagram: Route to Chaos', 'FontSize', 14);
legend('Location', 'northwest');
grid on;

saveas(gcf, 'figures/zhang_bifurcation_matlab.png');
fprintf('  Saved: figures/zhang_bifurcation_matlab.png\n');

%% Part 4: Phase portraits at different c values
fprintf('  Generating phase portraits at key c values...\n');

c_showcase = [5, 10, 15, 28];
figure('Position', [100, 100, 1200, 1000]);

for idx = 1:4
    c = c_showcase(idx);
    
    % Initial condition
    ic = [sqrt(b*(c-1)) + 0.5, sqrt(b*(c-1)), c-1];
    
    % Integrate
    [t, X] = ode45(@(t,X) zhang_ode(t,X,c), [0 200], ic, options);
    start_idx = floor(0.25*length(t));
    
    subplot(2,2,idx);
    plot(X(start_idx:end,1), X(start_idx:end,2), 'b-', 'LineWidth', 0.3);
    hold on;
    scatter(0, 0, 50, 'g', 'filled');
    val = sqrt(b*(c-1));
    scatter(val, val, 50, 'r', '^', 'filled');
    scatter(-val, -val, 50, 'b', 'v', 'filled');
    
    % Determine regime
    if c < hopf_point
        regime = 'Stable Spiral';
    elseif c < 24
        regime = 'Limit Cycle';
    else
        regime = 'Chaos';
    end
    
    xlabel('x', 'FontSize', 10);
    ylabel('y', 'FontSize', 10);
    title(sprintf('c = %d (%s)', c, regime), 'FontSize', 12);
    grid on;
end

sgtitle('Phase Portraits at Different c Values', 'FontSize', 14);
saveas(gcf, 'figures/zhang_c_comparison_matlab.png');
fprintf('  Saved: figures/zhang_c_comparison_matlab.png\n');

%% Summary
fprintf('\n=== BIFURCATION SEQUENCE SUMMARY ===\n');
fprintf('c < 1:        Only E0 exists. Trivially stable.\n');
fprintf('c = 1:        PITCHFORK BIFURCATION - E+ and E- born.\n');
fprintf('1 < c < %.2f: E+ and E- are STABLE SPIRALS.\n', hopf_point);
fprintf('c ≈ %.2f:     HOPF BIFURCATION - Limit cycles born.\n', hopf_point);
fprintf('%.2f < c < 24: STABLE LIMIT CYCLES.\n', hopf_point);
fprintf('c > 24:       PERIOD-DOUBLING → CHAOS.\n');
fprintf('c = 28:       FULL CHAOS - Strange butterfly attractor.\n');

fprintf('\n=== Bifurcation Analysis Complete! ===\n');
