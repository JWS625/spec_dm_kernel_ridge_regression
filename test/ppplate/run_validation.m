%% User settings
clearvars; close all; clc;
dataDirectory = "";                 % Directory containing the raw NPY files
numberOfTrainingPoints = 2388;
kernelType = "DM";                  % "DM" or "RBF"
allocationCase = 1:5;                 % One case or any subset of 1:5

%% Validation
experimentDirectory = fileparts(mfilename('fullpath'));
repositoryRoot = fileparts(fileparts(experimentDirectory));
sourceDirectory = fullfile(repositoryRoot,'src');
npyDirectory = fullfile(repositoryRoot,'external','npy-matlab','npy-matlab');
outputDirectory = fullfile(repositoryRoot,'results','ppplate','validation');
addpath(sourceDirectory,npyDirectory);
cleanupPath = onCleanup(@()rmpath(sourceDirectory,npyDirectory));
if ~isfolder(outputDirectory), mkdir(outputDirectory); end
dataDirectory = char(dataDirectory);
assert(~isempty(dataDirectory), ...
    'Set dataDirectory at the beginning of this script.');
assert(isfolder(dataDirectory), ...
    'Raw-data directory does not exist: %s',dataDirectory);
probeDataFile = fullfile(dataDirectory,'omega_cube_phaseA_0_phaseH_0.npy');
assert(isfile(probeDataFile), ...
    'Raw vorticity file was not found: %s',probeDataFile);

caseList = unique(allocationCase(:).','stable');
assert(~isempty(caseList) && all(caseList==fix(caseList)) && ...
    all(caseList>=1 & caseList<=5), ...
    'allocationCase must contain integer case numbers between 1 and 5.');
epsilon = nan(numel(caseList),1);
lambda = nan(numel(caseList),1);
optimalValidationMetric = nan(numel(caseList),1);
for caseIndex = 1:numel(caseList)
    currentCase = caseList(caseIndex);
    selected = specdm_ppplate_validate( ...
        numberOfTrainingPoints,kernelType,dataDirectory,currentCase);
    epsilon(caseIndex) = selected.epsilon;
    lambda(caseIndex) = selected.lambda;
    optimalValidationMetric(caseIndex) = ...
        selected.optimalValidationMetric;
end
outputFile = specdm_validation_path(outputDirectory, ...
    numberOfTrainingPoints,kernelType);
specdm_write_validation(outputFile,'allocation_case',caseList,epsilon, ...
    lambda,optimalValidationMetric);
fprintf('\nValidation result written to\n  %s\n',outputFile);
