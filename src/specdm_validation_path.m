function path = specdm_validation_path(outputDirectory,numberOfTrainingPoints,kernelType)
    kernelType = upper(string(kernelType));
    if ~any(kernelType == ["DM","RBF"])
        error('SpecDM:KernelType','kernelType must be "DM" or "RBF".');
    end
    if ~(isscalar(numberOfTrainingPoints) && numberOfTrainingPoints >= 1 && ...
            numberOfTrainingPoints == floor(numberOfTrainingPoints))
        error('SpecDM:TrainingPointCount', ...
            'numberOfTrainingPoints must be a positive integer.');
    end
    path = fullfile(outputDirectory,sprintf('validation_M%d_%s.csv', ...
        numberOfTrainingPoints,kernelType));
end
