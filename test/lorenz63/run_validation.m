%% User settings
clearvars; close all; clc;
numberOfTrainingPoints = 1000;
kernelType = "DM";                 % "DM" or "RBF"
trialID = 1:30;                    % One trial or any subset of 1:30

%% Validation
experimentDirectory = fileparts(mfilename('fullpath'));
repositoryRoot = fileparts(fileparts(experimentDirectory));
sourceDirectory = fullfile(repositoryRoot,'src');
resultVersion = 'training_sigma_discrete_vpt';
outputDirectory = fullfile(repositoryRoot,'results','lorenz63', ...
    resultVersion);
addpath(sourceDirectory);
cleanupPath = onCleanup(@()rmpath(sourceDirectory));
if ~isfolder(outputDirectory), mkdir(outputDirectory); end

trialList = unique(trialID(:).','stable');
assert(~isempty(trialList) && all(trialList==fix(trialList)) && ...
    all(trialList>=1 & trialList<=30), ...
    'trialID must contain integer trial numbers between 1 and 30.');
epsilon = nan(numel(trialList),1);
lambda = nan(numel(trialList),1);
optimalValidationMetric = nan(numel(trialList),1);
for trialIndex = 1:numel(trialList)
    currentTrialID = trialList(trialIndex);
    selected = specdm_lorenz63_validate( ...
        numberOfTrainingPoints,kernelType,currentTrialID);
    epsilon(trialIndex) = selected.epsilon;
    lambda(trialIndex) = selected.lambda;
    optimalValidationMetric(trialIndex) = ...
        selected.optimalValidationMetric;
end
outputFile = specdm_validation_path(outputDirectory, ...
    numberOfTrainingPoints,kernelType);
specdm_write_validation(outputFile,'trial_id',trialList,epsilon,lambda, ...
    optimalValidationMetric);
fprintf('\nValidation result written to\n  %s\n',outputFile);
