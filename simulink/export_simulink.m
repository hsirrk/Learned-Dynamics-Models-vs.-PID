% Runs the course RR_planar model with zero torque and saves state_x at 1 kHz
% to results/simulink_state_x.csv (used by test P1 in tests/test_plant.py).
% Run from MATLAB:  run('simulink/export_simulink.m')
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
mdl = 'RR_planar';
load_system(fullfile(here, mdl));
set_param(mdl, 'OutputOption', 'SpecifiedOutputTimes', 'OutputTimes', '0:0.001:30');
out = sim(mdl, 'StopTime', '30');
ts = out.state_x;
tq = (0:0.001:30)';
d = squeeze(ts.Data);
if size(d,1) ~= numel(ts.Time), d = d'; end
[tu, iu] = unique(ts.Time);
X = interp1(tu, d(iu,:), tq, 'pchip');
writematrix([tq X], fullfile(root, 'results', 'simulink_state_x.csv'));
close_system(mdl, 0);
disp(size(X));
