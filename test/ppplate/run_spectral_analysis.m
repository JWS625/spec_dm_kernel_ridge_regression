%% User settings
clearvars; close all; clc;
dataDirectory = "";                % Directory containing the raw NPY files
kernelType = "DM";                 % "DM" or "RBF"
numberOfModesToDisplay = 4;        % integer from 1 to 12

%% Spectral analysis
experimentDirectory = fileparts(mfilename('fullpath'));
repositoryRoot = fileparts(fileparts(experimentDirectory));
sourceDirectory = fullfile(repositoryRoot,'src');
npyDirectory = fullfile(repositoryRoot,'external','npy-matlab','npy-matlab');
outputDirectory = fullfile(repositoryRoot,'results','ppplate','spectral_analysis');
figureDirectory = fullfile(repositoryRoot,'pics','ppplate');
hyperparameterFile = fullfile(repositoryRoot,'hyperparams','ppplate', ...
    'five_model_hyperparameters_dm_rbf.csv');
addpath(sourceDirectory,npyDirectory);
cleanupPath = onCleanup(@()rmpath(sourceDirectory,npyDirectory));
if ~isfolder(outputDirectory), mkdir(outputDirectory); end
if ~isfolder(figureDirectory), mkdir(figureDirectory); end
dataDirectory = char(dataDirectory);
assert(~isempty(dataDirectory), ...
    'Set dataDirectory at the beginning of this script.');
assert(isfolder(dataDirectory), ...
    'Raw-data directory does not exist: %s',dataDirectory);
probeDataFile = fullfile(dataDirectory,'omega_cube_phaseA_0_phaseH_0.npy');
assert(isfile(probeDataFile), ...
    'Raw vorticity file was not found: %s',probeDataFile);

kernelType = upper(strtrim(convertCharsToStrings(kernelType)));
assert(kernelType=="DM" || kernelType=="RBF", ...
    'kernelType must be "DM" or "RBF".');
assert(isscalar(numberOfModesToDisplay) && ...
    numberOfModesToDisplay==fix(numberOfModesToDisplay) && ...
    numberOfModesToDisplay>=1 && numberOfModesToDisplay<=12, ...
    'numberOfModesToDisplay must be an integer from 1 to 12.');
assert(isfile(hyperparameterFile), ...
    'Missing frozen hyperparameter table: %s',hyperparameterFile);
hyperparameters = readtable(hyperparameterFile,'TextType','string');
selectedRow = hyperparameters( ...
    hyperparameters.split_id==1 & ...
    hyperparameters.kernel_family==kernelType & ...
    hyperparameters.pipeline=="proposed_joint_vpt",:);
assert(height(selectedRow)==1, ...
    'Expected one allocation-1 KRR selection for %s.',kernelType);
selected = struct('epsilon',selectedRow.epsilon, ...
    'lambda',selectedRow.lambda_reg,'allocationCase',1, ...
    'pipeline',"proposed_joint_vpt",'source',hyperparameterFile);

result = specdm_ppplate_spectral( ...
    kernelType,selected,dataDirectory,numberOfModesToDisplay);
stem = sprintf('spectral_analysis_allocation1_%s',kernelType);
save(fullfile(outputDirectory,[stem '.mat']),'result','selected','-v7.3');

%% Eigenvalues and spectral measures
figureHandle = figure('Visible','off','Color','w','Units','inches', ...
    'Position',[1 1 12 4.8]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
eigenvalueAxes = nexttile;
allEigenvalues = plot(eigenvalueAxes,real(result.eigenvalues), ...
    imag(result.eigenvalues),'.','Color',[.67 .67 .67], ...
    'MarkerSize',6); hold(eigenvalueAxes,'on');
angleGrid = linspace(0,2*pi,600);
unitCircle = plot(eigenvalueAxes,cos(angleGrid),sin(angleGrid),'k--', ...
    'LineWidth',1);
emphasized = result.groupedEigenvalueIndices;
selectedEigenvalues = plot(eigenvalueAxes, ...
    real(result.eigenvalues(emphasized)), ...
    imag(result.eigenvalues(emphasized)),'r.', 'MarkerSize',9);
axis(eigenvalueAxes,'equal');
xlim(eigenvalueAxes,[-1.08 1.08]);
ylim(eigenvalueAxes,[-1.08 1.08]);
xlabel(eigenvalueAxes,'$\mathrm{Re}(\zeta)$','Interpreter','latex');
ylabel(eigenvalueAxes,'$\mathrm{Im}(\zeta)$','Interpreter','latex');
title(eigenvalueAxes,sprintf( ...
    '%d groups, %d eigenvalues each', ...
    result.numberOfFrequencyComponents,result.numberOfBranches), ...
    'Interpreter','latex');
legend(eigenvalueAxes,[allEigenvalues unitCircle selectedEigenvalues], ...
    {'All eigenvalues','Unit circle','Grouped eigenvalues'}, ...
    'Location','southoutside','Box','off','NumColumns',2);

spectrumAxes = nexttile;
smoothedMeasure = semilogy(spectrumAxes,result.frequency, ...
    result.spectralMeasure,'Color',[.10 .35 .75],'LineWidth',1.3);
hold(spectrumAxes,'on');
semilogy(spectrumAxes,result.peakFrequency, ...
    result.spectralMeasure(result.spectralPeakIndex),'o', ...
    'Color',[.10 .35 .75],'MarkerFaceColor','w','MarkerSize',4, ...
    'HandleVisibility','off');
componentFrequency = result.frequencyGroups.peakFrequency;
dotFrequency = repmat(componentFrequency,1,result.numberOfBranches);
discreteSpectrum = semilogy(spectrumAxes,dotFrequency(:), ...
    max(result.modalSpectrum(:),realmin),'r.','MarkerSize',8);
legendHandles = [smoothedMeasure discreteSpectrum];
legendLabels = {'Smoothed spectral measure','Discrete spectrum'};
xlim(spectrumAxes,[.05 5.1]);
ylim(spectrumAxes,[1e-5 4e1]);
set(spectrumAxes,'XScale','log','YScale','log');
xlabel(spectrumAxes,'Frequency (Hz)');
ylabel(spectrumAxes,'Spectral density');
legend(spectrumAxes,legendHandles,legendLabels, ...
    'Location','southoutside','Box','off');
axesHandles = findall(figureHandle,'Type','axes');
set(axesHandles,'FontName','Times New Roman','FontSize',14,'LineWidth',1, ...
    'TickLabelInterpreter','latex');
figureFile = fullfile(figureDirectory,[stem '.pdf']);
exportgraphics(figureHandle,figureFile,'ContentType','vector');

%% Physical vorticity mode shapes
modeFigureHeight = max(3.0,1.9*numberOfModesToDisplay);
modeFigure = figure('Visible','off','Color','w','Units','inches', ...
    'Position',[1 1 8 modeFigureHeight]);
modeLayout = tiledlayout(numberOfModesToDisplay,2, ...
    'TileSpacing','compact','Padding','compact');
colormap(modeFigure,blueWhiteRed(256));
for modeID = 1:numberOfModesToDisplay
    modeShape = result.modeShapes(:,:,modeID);
    displayScale = robustScale(modeShape);
    realAxes = nexttile(modeLayout,2*modeID-1);
    imagesc(realAxes,real(modeShape)/displayScale,[-1 1]);
    formatModeAxes(realAxes);
    ylabel(realAxes,sprintf('Mode %d',modeID));
    imaginaryAxes = nexttile(modeLayout,2*modeID);
    imagesc(imaginaryAxes,imag(modeShape)/displayScale,[-1 1]);
    formatModeAxes(imaginaryAxes);
    if modeID == 1
        title(realAxes,'Real part');
        title(imaginaryAxes,'Imaginary part');
    end
end
title(modeLayout,sprintf( ...
    ['Physical vorticity modes for group 1, ', ...
    '$f_1^{\\mathrm{DM}}=%.4f$ Hz'],result.modeShapeFrequency), ...
    'Interpreter','latex');
modeAxes = findall(modeFigure,'Type','axes');
set(modeAxes,'FontName','Times New Roman','FontSize',12,'LineWidth',.8, ...
    'TickLabelInterpreter','latex');
modeFigureFile = fullfile(figureDirectory,[stem '_mode_shapes.pdf']);
exportgraphics(modeFigure,modeFigureFile,'ContentType','vector');

fprintf(['Spectral result: %s\nSpectral figure: %s\n', ...
    'Mode-shape figure: %s\n'], ...
    fullfile(outputDirectory,[stem '.mat']),figureFile,modeFigureFile);

function scale = robustScale(modeShape)
values = sort(abs([real(modeShape(:));imag(modeShape(:))]));
scale = values(max(1,ceil(.99*numel(values))));
if ~(isfinite(scale) && scale>0), scale = 1; end
end

function formatModeAxes(axesHandle)
    axis(axesHandle,'image');
    set(axesHandle,'YDir','normal','XTick',[],'YTick',[]);
    box(axesHandle,'on');
end

function map = blueWhiteRed(numberOfColors)
    half = floor(numberOfColors/2);
    blue = [linspace(0,1,half)' linspace(.25,1,half)' ones(half,1)];
    redCount = numberOfColors-half;
    red = [ones(redCount,1) linspace(1,.15,redCount)' ...
        linspace(1,.15,redCount)'];
    map = [blue;red];
end
