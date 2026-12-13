%% User settings
clearvars; close all; clc;
numberOfTrainingPoints = 1000;
kernelType = "DM";                 % "DM" or "RBF"
model = "KRR";                     % "KRR", "Pan kEDMD", "Kostic PCR",
                                   % "Kostic KRR", or "Philipp kEDMD"
prediction = "recursive";          % "recursive" or "linear"
trialID = 1:30;                    % One trial or any subset of 1:30
plotTrialID = 1;                   % One trial from trialID to plot

%% Reproducible test-bank settings
testSeed = 2026;
numberOfTestTrajectories = 500;
targetTestLyapunovTime = 22;
timeStep = .05;
lyapunovExponent = .91;
burninTime = 100;
odeOptions = odeset('RelTol',1e-15,'AbsTol',1e-15);

%% Test prediction
experimentDirectory = fileparts(mfilename('fullpath'));
repositoryRoot = fileparts(fileparts(experimentDirectory));
sourceDirectory = fullfile(repositoryRoot,'src');
outputDirectory = fullfile(repositoryRoot,'results','lorenz63');
figureDirectory = fullfile(repositoryRoot,'pics','lorenz63');
hyperparameterFile = fullfile(repositoryRoot,'hyperparams','lorenz63', ...
    'five_model_hyperparameters_dm_rbf.csv');
addpath(sourceDirectory);
cleanupPath = onCleanup(@()rmpath(sourceDirectory));
if ~isfolder(outputDirectory), mkdir(outputDirectory); end
if ~isfolder(figureDirectory), mkdir(figureDirectory); end

assert(numberOfTrainingPoints==1000, ...
    'The frozen five-model hyperparameters use M=1000.');
assert(isfile(hyperparameterFile), ...
    'Missing frozen hyperparameter table: %s',hyperparameterFile);

hyperparameters = readtable(hyperparameterFile,'TextType','string');
modelNames = ["KRR","Pan kEDMD","Kostic PCR","Kostic KRR", "Philipp kEDMD"];
modelPipelines = ["proposed_joint_vpt","pan_kdmd","kostic_pcr", "kostic_krr","philipp_kedmd"];
modelTags = ["KRR","Pan_kEDMD","Kostic_PCR","Kostic_KRR", "Philipp_kEDMD"];

modelIndex = find(strcmpi(strtrim(model),modelNames),1);
assert(~isempty(modelIndex), ['model must be "KRR", "Pan kEDMD", "Kostic PCR", ' '"Kostic KRR", or "Philipp kEDMD".']);
modelName = modelNames(modelIndex);
pipeline = modelPipelines(modelIndex);
modelTag = modelTags(modelIndex);
predictionMode = lower(strtrim(string(prediction)));
assert(predictionMode=="recursive" || predictionMode=="linear",'prediction must be "recursive" or "linear".');
fprintf('Generating the deterministic %d-trajectory test bank.\n', ...
    numberOfTestTrajectories);
[testSegmentsRaw,testHorizonSteps] = generateTestBank(testSeed, ...
    numberOfTestTrajectories,targetTestLyapunovTime,timeStep, ...
    lyapunovExponent,burninTime,odeOptions);
assert(testHorizonSteps==484 && ...
    isequal(size(testSegmentsRaw),[500 3 485]), ...
    'The generated test bank does not match the specified experiment.');
trialList = unique(trialID(:).','stable');
assert(~isempty(trialList) && all(trialList==fix(trialList)) && all(trialList>=1 & trialList<=30), 'trialID must contain integer trial numbers between 1 and 30.');
assert(isscalar(plotTrialID) && plotTrialID==fix(plotTrialID) && ...
    ismember(plotTrialID,trialList), ...
    'plotTrialID must be one of the trials specified by trialID.');

vpt = nan(numel(trialList),1);
epsilon = nan(numel(trialList),1);
lambda = nan(numel(trialList),1);
rank = nan(numel(trialList),1);
etaU = nan(numel(trialList),1);

for trialIndex = 1:numel(trialList)
    currentTrialID = trialList(trialIndex);
    selectedRow = hyperparameters( ...
        hyperparameters.trial_id==currentTrialID & ...
        hyperparameters.kernel_family==upper(kernelType) & ...
        hyperparameters.pipeline==pipeline,:);
    assert(height(selectedRow)==1, ...
        'Expected one %s selection for trial %d and %s.', ...
        modelName,currentTrialID,upper(kernelType));
    selected = struct('epsilon',selectedRow.epsilon, ...
        'lambda',selectedRow.lambda_reg,'trialID',currentTrialID, ...
        'rank',selectedRow.rank,'pipeline',pipeline, ...
        'source',hyperparameterFile);
    result = specdm_lorenz63_test( ...
        numberOfTrainingPoints,kernelType,selected,currentTrialID, ...
        testSegmentsRaw,predictionMode);
    if predictionMode=="recursive"
        stem = sprintf('test_prediction_%s_trial%02d_M%d_%s', ...
            modelTag,currentTrialID,numberOfTrainingPoints,upper(kernelType));
    else
        stem = sprintf('test_prediction_linear_%s_trial%02d_M%d_%s', ...
            modelTag,currentTrialID,numberOfTrainingPoints,upper(kernelType));
    end
    resultFile = fullfile(outputDirectory,[stem '.mat']);
    save(resultFile,'result','selected','-v7.3');
    errorTable = table(result.time,result.lyapunovTime, ...
        result.normalizedError,'VariableNames', ...
        {'time','lyapunov_time','normalized_error'});
    writetable(errorTable,fullfile(outputDirectory,[stem '_error.csv']));
    trajectoryID = (1:result.testTrajectoryCount).';
    trajectoryVPT = table(trajectoryID,result.vptLyapunovTimeByTrajectory, ...
        result.censored,'VariableNames', ...
        {'trajectory_id','vpt_lyapunov_time','censored'});
    writetable(trajectoryVPT,fullfile(outputDirectory,[stem '_vpt.csv']));

    figureFile = "";
    if currentTrialID == plotTrialID
        figureHandle = figure('Visible','off','Color','w','Units','inches', ...
            'Position',[1 1 7.2 5.1]);
        tiledlayout(2,1,'TileSpacing','compact','Padding','compact');
        nexttile;
        plot(result.lyapunovTime,result.truth(:,1),'k-','LineWidth',1.5); hold on;
        plot(result.lyapunovTime,result.prediction(:,1), ...
            'Color',[.80 .20 .15],'LineWidth',1.25);
        ylabel('$x_1$','Interpreter','latex');
        predictionLabel = sprintf('%s %s %s prediction', ...
            upper(kernelType),modelName,predictionMode);
        legend({'Truth',predictionLabel},'Location','best','Box','off');
        nexttile;
        plot(result.lyapunovTime,result.normalizedError, ...
            'Color',[.10 .35 .75],'LineWidth',1.5); hold on;
        yline(.3,'k--','LineWidth',1);
        xlabel('Lyapunov time'); ylabel('Normalized error');
        axesHandles = findall(figureHandle,'Type','axes');
        set(axesHandles,'FontName','Times New Roman','FontSize',14, ...
            'LineWidth',1,'TickLabelInterpreter','latex');
        figureFile = fullfile(figureDirectory,[stem '.pdf']);
        exportgraphics(figureHandle,figureFile,'ContentType','vector');
        close(figureHandle);
    end

    vpt(trialIndex) = result.vptLyapunovTime;
    epsilon(trialIndex) = selected.epsilon;
    lambda(trialIndex) = selected.lambda;
    rank(trialIndex) = selected.rank;
    etaU(trialIndex) = result.isometryDefect;
    fprintf(['Trial %02d %s %s %s mean VPT over %d trajectories: ', ...
        '%.6f Lyapunov times.\n', ...
        'Isometry defect eta_U (dimension %d): %.15g.\n', ...
        'Result: %s\n'],currentTrialID,upper(kernelType), ...
        modelName,predictionMode,result.testTrajectoryCount, ...
        vpt(trialIndex),result.isometryDimension,etaU(trialIndex), ...
        resultFile);
    if currentTrialID == plotTrialID
        fprintf('Figure: %s\n',figureFile);
    end
end

kernel = repmat(upper(kernelType),numel(trialList),1);
modelColumn = repmat(modelName,numel(trialList),1);
pipelineColumn = repmat(pipeline,numel(trialList),1);
predictionColumn = repmat(predictionMode,numel(trialList),1);
propagationColumn = repmat(result.model.propagation,numel(trialList),1);
trialResults = table(trialList(:),kernel,modelColumn,pipelineColumn, ...
    predictionColumn,propagationColumn,epsilon,lambda,rank,vpt,etaU, ...
    'VariableNames',{'trial_id','kernel','model','pipeline', ...
    'prediction_mode','propagation','epsilon','lambda','rank', ...
    'vpt_lyapunov_time','eta_U'});
if predictionMode=="recursive"
    summaryStem = sprintf('test_vpt_summary_%s_M%d_%s', ...
        modelTag,numberOfTrainingPoints,upper(kernelType));
else
    summaryStem = sprintf('test_vpt_summary_linear_%s_M%d_%s', ...
        modelTag,numberOfTrainingPoints,upper(kernelType));
end
summaryFile = fullfile(outputDirectory,[summaryStem '.csv']);
writetable(trialResults,summaryFile);

numberOfTrials = numel(trialList);
meanVPT = mean(vpt);
standardDeviationVPT = std(vpt,1); % Population standard deviation (NumPy default)
minimumVPT = min(vpt);
maximumVPT = max(vpt);
meanEtaU = mean(etaU);
standardDeviationEtaU = std(etaU,1); % Population standard deviation
minimumEtaU = min(etaU);
maximumEtaU = max(etaU);
statistics = table(upper(kernelType),modelName,pipeline,predictionMode, ...
    result.model.propagation,numberOfTrials,meanVPT, ...
    standardDeviationVPT,minimumVPT,maximumVPT,meanEtaU, ...
    standardDeviationEtaU,minimumEtaU,maximumEtaU, ...
    'VariableNames',{'kernel','model','pipeline','prediction_mode', ...
    'propagation','number_of_trials','mean_vpt', ...
    'standard_deviation_vpt','minimum_vpt','maximum_vpt','mean_eta_U', ...
    'standard_deviation_eta_U','minimum_eta_U','maximum_eta_U'});
statisticsFile = fullfile(outputDirectory,[summaryStem '_statistics.csv']);
writetable(statistics,statisticsFile);
fprintf(['\n%s %s %s, M=%d, %d trials: mean VPT = %.6f, ', ...
    'standard deviation = %.6f Lyapunov times.\n', ...
    'Mean eta_U = %.15g, standard deviation = %.15g.\n', ...
    'Trial summary: %s\nStatistics: %s\n'],upper(kernelType),modelName, ...
    predictionMode,numberOfTrainingPoints,numberOfTrials,meanVPT, ...
    standardDeviationVPT,meanEtaU,standardDeviationEtaU, ...
    summaryFile,statisticsFile);

function [segments,testSteps] = generateTestBank(seed,numberOfTrajectories, ...
        targetLyapunovTime,timeStep,lyapunovExponent,burninTime,odeOptions)
odefun = @(~,x) [10*(x(2)-x(1)); ...
    x(1)*(28-x(3))-x(2);x(1)*x(2)-(8/3)*x(3)];
testSteps = round(targetLyapunovTime/(lyapunovExponent*timeStep));
snapshotsPerTrajectory = testSteps+1;

rng(seed,'twister');
initial = (rand(3,1)-.5)*4;
[~,burn] = ode45(odefun,[1e-6 1 burninTime],initial,odeOptions);
afterBurnin = burn(end,:).';

totalSnapshots = numberOfTrajectories*snapshotsPerTrajectory;
tspan = [1e-6,(1:totalSnapshots)*timeStep];
[~,raw] = ode45(odefun,tspan,afterBurnin,odeOptions);
longTrajectory = raw(2:end,:);

segments = zeros(numberOfTrajectories,3,snapshotsPerTrajectory);
for trajectory = 1:numberOfTrajectories
    index = (trajectory-1)*snapshotsPerTrajectory+ ...
        (1:snapshotsPerTrajectory);
    segments(trajectory,:,:) = longTrajectory(index,:).';
end
end
