%% User settings
clearvars; close all; clc;
kernelType = "DM";
M_list = [1000, 2000]; % Use [] to run every M in the model table.
spectralOrder = 6;
spectralSmoothing = .05;
spectralThetaStep = .0002;

%% Reproducible Lorenz-63 data settings
trainingSeedBase = 730000;
timeStep = .05;
burninTime = 100;
prefixTransitions = 1000;
odeOptions = odeset('RelTol',1e-15,'AbsTol',1e-15);

%% Spectral analysis
experimentDirectory = fileparts(mfilename('fullpath'));
repositoryRoot = fileparts(fileparts(experimentDirectory));
sourceDirectory = fullfile(repositoryRoot,'src');
hyperparameterFile = fullfile(repositoryRoot,'hyperparams','lorenz63', ...
    'dmkrr_spectral_convergence_hyperparameters.csv');
referenceFile = fullfile(repositoryRoot,'reference','lorenz63', ...
    'reference_mpedmd_fullstate_M_100000_d_1000.mat');
checkpointDirectory = fullfile(repositoryRoot,'results','lorenz63', ...
    'spectral_measure_convergence');
figureDirectory = fullfile(repositoryRoot,'pics','lorenz63');
modelResultFile = fullfile(checkpointDirectory, ...
    'spectral_convergence_results.csv');

addpath(sourceDirectory);
cleanupPath = onCleanup(@()rmpath(sourceDirectory));

if ~isfolder(checkpointDirectory), mkdir(checkpointDirectory); end
if ~isfolder(figureDirectory), mkdir(figureDirectory); end

assert(isfile(hyperparameterFile), ...
    'Missing frozen hyperparameter table: %s',hyperparameterFile);
assert(isfile(referenceFile),'Missing spectral reference: %s',referenceFile);

models = readtable(hyperparameterFile,'TextType','string');
required = {'trial_id','M','kernel','epsilon','lambda'};

assert(all(ismember(required,models.Properties.VariableNames)), ...
    'The trained-model table is missing a required column.');
assert(height(unique(models(:,{'trial_id','M','kernel'}),'rows')) == ...
    height(models),'The trained-model table contains duplicate models.');

models.kernel = upper(models.kernel);
kernelType = upper(strtrim(kernelType));
assert(isscalar(kernelType) && any(kernelType==["DM","RBF"]), ...
    'kernelType must be "DM" or "RBF".');
models = models(models.kernel==kernelType,:);
assert(~isempty(models), ...
    'No saved spectral hyperparameters are available for %s.',kernelType);
availableM = sort(unique(models.M)).';
maximumTrajectoryM = max(availableM);
if isempty(M_list)
    M_list = availableM;
else
    M_list = sort(unique(M_list(:))).';
    assert(all(ismember(M_list,availableM)), ...
        'M_list contains a value that is not present in the model table.');
end

models = models(ismember(models.M,M_list),:);
rowsToRun = (1:height(models)).';
errorColumns = {'positive_L2_error_x','positive_L2_error_y', ...
    'positive_L2_error_z','positive_L2_error_rms'};
for column = errorColumns
    if ~ismember(column{1},models.Properties.VariableNames)
        models.(column{1}) = nan(height(models),1);
    end
end
if ~ismember('isometry_defect',models.Properties.VariableNames)
    models.isometry_defect = nan(height(models),1);
end
spectrum = struct('theta',-pi:spectralThetaStep:pi, ...
    'order',spectralOrder,'smoothing',spectralSmoothing);
reference = loadReference(referenceFile,spectrum);

loadedTrial = NaN;
for runIndex = 1:numel(rowsToRun)
    row = rowsToRun(runIndex);
    trialID = models.trial_id(row);
    M = models.M(row);
    selected = struct('epsilon',models.epsilon(row), ...
        'lambda',models.lambda(row));
    if trialID ~= loadedTrial
        fprintf('Generating deterministic training data for trial %02d.\n', ...
            trialID);
        trainingRaw = generateTrainingTrajectory(trialID,maximumTrajectoryM, ...
            trainingSeedBase,timeStep,burninTime,prefixTransitions, ...
            odeOptions);
        loadedTrial = trialID;
    end

    checkpointFile = fullfile(checkpointDirectory, ...
        sprintf('trial_%02d_M_%05d_%s.mat',trialID,M,lower(kernelType)));
    fprintf('Computing trial %02d, M=%d, %s.\n',trialID,M,kernelType);
    result = specdm_lorenz63_spectral(trainingRaw(1:M+1,:), ...
        kernelType,selected,spectrum,reference);
    save(checkpointFile,'result','-v7.3');
    models{row,errorColumns(1:3)} = reshape(result.positiveL2Error,1,3);
    models.positive_L2_error_rms(row) = result.positiveL2ErrorRms;
    models.isometry_defect(row) = result.isometryDefect;
    writetable(models,modelResultFile);
end

figureFiles = plotSpectralMeasuresByTrial(models,checkpointDirectory, ...
    figureDirectory,kernelType,spectrum,reference);
fprintf('\nUpdated spectral errors: %s\n',modelResultFile);
fprintf('Checkpoints: %s\n',checkpointDirectory);
fprintf('%d spectral-measure comparison figures: %s\n', ...
    numel(figureFiles),figureDirectory);

function reference = loadReference(referenceFile,spectrum)
input = load(referenceFile,'xi_ref_all','theta_range_ref', ...
    'state_mean_saved','order_saved','epsilon_smear_saved', ...
    'M_ref_saved','d_delay_saved');
required = {'xi_ref_all','theta_range_ref','state_mean_saved', ...
    'order_saved','epsilon_smear_saved','M_ref_saved','d_delay_saved'};
assert(all(isfield(input,required)), ...
    'The mpEDMD spectral reference is incomplete.');
theta = reshape(double(input.theta_range_ref),1,[]);
density = double(input.xi_ref_all);
if size(density,2) ~= numel(theta) && size(density,1) == numel(theta)
    density = density.';
end
assert(isequal(size(density),[3,numel(theta)]), ...
    'The mpEDMD spectral reference has unexpected dimensions.');
assert(numel(theta)==numel(spectrum.theta) && ...
    max(abs(theta-spectrum.theta)) < 1e-12 && ...
    double(input.order_saved)==spectrum.order && ...
    abs(double(input.epsilon_smear_saved)-spectrum.smoothing) < 1e-14, ...
    ['The independent spectral settings do not match the settings used ', ...
    'to generate the mpEDMD reference density.']);
reference = struct('density',density, ...
    'stateMean',reshape(double(input.state_mean_saved),1,[]), ...
    'trainingPoints',double(input.M_ref_saved), ...
    'delayDimension',double(input.d_delay_saved));
end

function figureFiles = plotSpectralMeasuresByTrial(models,checkpointDirectory, ...
        figureDirectory,kernelType,spectrum,reference)
trainingSizes = sort(unique(models.M)).';
trialIDs = sort(unique(models.trial_id)).';
numberOfTheta = numel(spectrum.theta);
densityBySize = nan(numel(trainingSizes),3,numberOfTheta);
positive = spectrum.theta>=0;
theta = spectrum.theta(positive);
componentLabels = ["x","y","z"];
colors = lines(numel(trainingSizes));
if kernelType == "DM"
    modelLabel = "DMKRR";
else
    modelLabel = "RBF-KRR";
end
figureFiles = strings(numel(trialIDs),1);

for trialIndex = 1:numel(trialIDs)
    trialID = trialIDs(trialIndex);
    densityBySize(:) = NaN;
    available = false(numel(trainingSizes),1);
    for sizeIndex = 1:numel(trainingSizes)
        M = trainingSizes(sizeIndex);
        row = models(models.trial_id==trialID & models.M==M,:);
        if isempty(row), continue; end
        assert(height(row)==1, ...
            'Expected one spectral model for trial %d and M=%d.',trialID,M);
        checkpointFile = fullfile(checkpointDirectory, ...
            sprintf('trial_%02d_M_%05d_%s.mat',trialID,M,lower(kernelType)));
        input = load(checkpointFile,'result');
        assert(isequal(size(input.result.density),[3 numberOfTheta]) && ...
            max(abs(input.result.theta-spectrum.theta)) < 1e-12, ...
            'Checkpoint %s uses an unexpected spectral grid.',checkpointFile);
        densityBySize(sizeIndex,:,:) = input.result.density;
        available(sizeIndex) = true;
    end
    assert(any(available),'No spectral checkpoints are available for trial %d.',trialID);

    figureHandle = figure('Visible','off','Color','w','Units','inches', ...
        'Position',[1 1 10.5 3.4]);
    tiledlayout(1,3,'TileSpacing','compact','Padding','compact');
    for component = 1:3
        axesHandle = nexttile;
        hold(axesHandle,'on');
        plot(axesHandle,theta,reference.density(component,positive), ...
            'k-','LineWidth',1.8, ...
            'DisplayName',sprintf('mpEDMD reference, M=%d, d=%d', ...
            reference.trainingPoints,reference.delayDimension));
        for sizeIndex = find(available).'
            density = reshape(densityBySize(sizeIndex,component,:),1,[]);
            plot(axesHandle,theta,density(positive),'-', ...
                'Color',colors(sizeIndex,:),'LineWidth',1.2, ...
                'DisplayName',sprintf('%s, M=%d', ...
                modelLabel,trainingSizes(sizeIndex)));
        end
        xlim(axesHandle,[0 pi]);
        xticks(axesHandle,[0 pi/2 pi]);
        xticklabels(axesHandle,{'$0$','$\pi/2$','$\pi$'});
        grid(axesHandle,'on');
        box(axesHandle,'off');
        xlabel(axesHandle,'$\theta$','Interpreter','latex');
        ylabel(axesHandle,sprintf('$\\xi_{%s}(\\theta)$', ...
            componentLabels(component)),'Interpreter','latex');
        title(axesHandle,sprintf('$%s$ observable',componentLabels(component)), ...
            'Interpreter','latex');
        set(axesHandle,'FontName','Times New Roman','FontSize',12, ...
            'LineWidth',1,'TickLabelInterpreter','latex');
        if component == 1
            legend(axesHandle,'Location','best','Box','off', ...
                'Interpreter','latex');
        end
    end
    figureFiles(trialIndex) = fullfile(figureDirectory,sprintf( ...
        'spectral_measures_trial%02d_%s_vs_mpEDMD.pdf',trialID,kernelType));
    exportgraphics(figureHandle,figureFiles(trialIndex), ...
        'ContentType','vector');
    close(figureHandle);
end
end

function trainingRaw = generateTrainingTrajectory(trialID,maximumM, ...
        seedBase,timeStep,burninTime,prefixTransitions,odeOptions)
odefun = @(~,x) [10*(x(2)-x(1)); ...
    x(1)*(28-x(3))-x(2);x(1)*x(2)-(8/3)*x(3)];
rng(seedBase+trialID,'twister');
initial = (rand(3,1)-.5)*4;
[~,burn] = ode45(odefun,[1e-6 1 burninTime],initial,odeOptions);
afterBurnin = burn(end,:).';

tspan = [1e-6,(1:(prefixTransitions+1))*timeStep];
[~,raw] = ode45(odefun,tspan,afterBurnin,odeOptions);
trainingRaw = raw(2:end,:);

additionalTransitions = maximumM-prefixTransitions;
if additionalTransitions > 0
    tspan = [0,(1:additionalTransitions)*timeStep];
    [~,tail] = ode45(odefun,tspan,trainingRaw(end,:).',odeOptions);
    trainingRaw = [trainingRaw;tail(2:end,:)];
elseif additionalTransitions < 0
    trainingRaw = trainingRaw(1:maximumM+1,:);
end
assert(isequal(size(trainingRaw),[maximumM+1 3]), ...
    'Trial %d produced an unexpected training-trajectory size.',trialID);
end
