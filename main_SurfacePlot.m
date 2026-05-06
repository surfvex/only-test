close all
clear

% Radar parameters
prf = 500000;      % PRF (Hz)

% Sea surface
L = 100;        % Sea surface length (m) 
N = 512;
resSurface = L/N;%L/2^11; % Resolution of sea surface (m)


% Setup sensor trajectory and simulation times
rdrht = 100;                                   % Radar platform height (m) 
rdrpos = [-L/2 0 rdrht];                       % Radar position [x y z] (m)
numPulses = prf; %1024                             % Number of pulses 
scenarioUpdateTime = 1/prf;                    % Scenario update time (sec) 
scenarioUpdateRate = prf;                      % Scenario update rate (Hz)
simTime = scenarioUpdateTime.*(numPulses - 1); % Overall simulation time (sec) 

% Create scenario
scene = radarScenario('UpdateRate',scenarioUpdateRate, ...
    'IsEarthCentered',false,'StopTime',simTime);

% Define Elfouhaily sea spectrum 
seaSpec = seaSpectrum('Resolution',resSurface) % See Elfouhaily reference

% Configure sea surface
% vw = 19;        % Wind speed (knots)
% knots2mps = 0.514444; % Knots to meters/sec
% vw = vw*knots2mps; % Wind speed (m/s)
U=5;
Udir=0;
seaSurf = seaSurface(scene,'SpectralModel',seaSpec, ...
    'WindSpeed',U,'WindDirection',Udir,'Boundary',[-L/2 L/2; -L/2 L/2])

% Plot sea surface and radar 
x = -L/2:resSurface:(L/2 - 1); 
y = -L/2:resSurface:(L/2 - 1); 
[xGrid,yGrid] = meshgrid(x,y);
z = height(seaSurf,[xGrid(:).'; yGrid(:).'],scene.SimulationTime); 
helperSeaSurfacePlot(x,y,z,rdrpos)

z = reshape(z,numel(x),numel(y));
Sea.x=x;
Sea.y=y;
Sea.z=z;
Sea.U=U;
Sea.Udir=Udir;

sigHgt = (max(z(:))-min(z(:)))/3;
[mss,mssa,mssc] = CalMSS(z,resSurface,resSurface);

%%
function helperSeaSurfacePlot(x,y,z,rdrpos)
% Plot sea elevations

% Color map for sea elevation plot
seaColorMap = SeaColorMap(256);

% Plot
figure
z = reshape(z,numel(x),numel(y)); 
surf(x,y,z)
hold on
% plot3(rdrpos(1),rdrpos(2),rdrpos(3),'ok','LineWidth',2,'MarkerFaceColor','k')
% legend('Sea Surface','Location','Best')
shading interp
% axis equal
xlabel('X (m)')
ylabel('Y (m)')
zlabel('Elevations (m)')
stdZ = std(z(:));
minC = -4*stdZ;
maxC = 4*stdZ;
minZ = min(minC,rdrpos(3)); 
maxZ = max(maxC,rdrpos(3)); 
title('Sea Surface Elevations')
axis tight

% zlim([-5 20])
zlim([-3*stdZ maxZ/5])

hC = colorbar; % ('southoutside')
colormap(seaColorMap)
hC.Label.String = 'Elevations (m)';
hC.Limits = [minC maxC];
drawnow
pause(0.25)
end
