function plot_slice(ncfile, height, pngfile)
% PLOT_SLICE  Top-view wind-speed slice of a QES-Winds output file.
%   plot_slice('buildings_windsOut.nc', 10, 'slice.png')
% Run without a screen:  matlab -batch "addpath('bench/tools'); plot_slice(...)"
x = ncread(ncfile, 'x');  y = ncread(ncfile, 'y');  z = ncread(ncfile, 'z');
u = ncread(ncfile, 'u');  v = ncread(ncfile, 'v');  w = ncread(ncfile, 'w');
icell = ncread(ncfile, 'icell');          % MATLAB order is (x, y, z, t)
[~, k] = min(abs(z - height));
speed = sqrt(u(:,:,k,1).^2 + v(:,:,k,1).^2 + w(:,:,k,1).^2);
speed(icell(:,:,k,1) == 0) = NaN;         % blank out buildings
fprintf('size(u) = [%s], slice at z = %.1f m, max speed %.2f m/s\n', num2str(size(u)), z(k), max(speed(:)));
fig = figure('Visible', 'off');
pcolor(x, y, speed'); shading flat; axis equal tight; colorbar;
hold on
s = 8;                                    % arrow spacing in cells
quiver(x(1:s:end), y(1:s:end), u(1:s:end,1:s:end,k,1)', v(1:s:end,1:s:end,k,1)', 'w');
xlabel('x (m)'); ylabel('y (m)'); title(sprintf('wind speed (m/s) at z = %.1f m', z(k)));
exportgraphics(fig, pngfile, 'Resolution', 130);
fprintf('wrote %s\n', pngfile);
end
