function data = specdm_lorenz63_data(numberOfTrainingPoints,trialID,dataMode)
    
    dataMode = lower(string(dataMode));
    if ~isscalar(dataMode) || ~any(dataMode == ["training","validation"])
        error('SpecDM:LorenzDataMode', ...
            'dataMode must be "training" or "validation".');
    end
    cfg = lorenzConfiguration(numberOfTrainingPoints,trialID);
    odefun = @(~,x) [10*(x(2)-x(1)); ...
        x(1)*(28-x(3))-x(2);x(1)*x(2)-(8/3)*x(3)];

    rng(cfg.trainingSeed,'twister');
    initial = (rand(3,1)-.5)*4;
    trainingInitial = burnInitialCondition(odefun,initial,cfg);
    tspan = [1e-6,(1:(numberOfTrainingPoints+1))*cfg.dt];
    [~,raw] = ode45(odefun,tspan,trainingInitial,cfg.odeOptions);
    trainingRaw = raw(2:end,:);
    Xraw = trainingRaw(1:end-1,:);
    Yraw = trainingRaw(2:end,:);
    stateMean = mean(Xraw,1);
    X = Xraw-stateMean;
    Y = Yraw-stateMean;
    distanceScaleSquared = max(specdm_pairwise_sqdist(X,X),[],'all');
    if ~(isfinite(distanceScaleSquared) && distanceScaleSquared > 0)
        error('SpecDM:LorenzDistanceScale','The Lorenz distance scale is invalid.');
    end
    referenceStd = std(Xraw,0,1);
    referenceStd(~isfinite(referenceStd) | referenceStd < 1e-14) = 1;

    sample = struct('X',X,'Y',Y,'stateMean',stateMean, ...
        'distanceScaleSquared',distanceScaleSquared);
    data = struct('cfg',cfg,'sample',sample,'referenceStd',referenceStd);

    if dataMode == "validation"
        rng(cfg.validationSeed,'twister');
        initial = (rand(3,1)-.5)*4;
        validationInitial = burnInitialCondition(odefun,initial,cfg);
        nValidation = round(cfg.validationDuration/cfg.dt);
        tspan = [1e-6,(1:(nValidation+1))*cfg.dt];
        [~,raw] = ode45(odefun,tspan,validationInitial,cfg.odeOptions);
        data.validationRaw = raw(2:end,:);
    end

end

function cfg = lorenzConfiguration(numberOfTrainingPoints,trialID)
    if ~(isscalar(numberOfTrainingPoints) && numberOfTrainingPoints >= 1 && ...
            numberOfTrainingPoints == floor(numberOfTrainingPoints))
        error('SpecDM:TrainingPointCount', ...
            'numberOfTrainingPoints must be a positive integer.');
    end
    if ~(isscalar(trialID) && trialID >= 1 && trialID <= 30 && ...
            trialID == floor(trialID))
        error('SpecDM:LorenzTrialID','trialID must be an integer from 1 through 30.');
    end
    cfg = struct();
    cfg.dt = .05;
    cfg.lyapunovExponent = .91;
    cfg.vptThreshold = .3;
    cfg.absoluteStateLimit = 1e12;
    cfg.burninTime = 100;
    cfg.trainingSeed = 730000+trialID;
    cfg.validationSeed = 910000+trialID;
    cfg.validationDuration = 50;
    cfg.validationStartSteps = [0 250 500];
    cfg.validationHorizon = 500;
    cfg.odeOptions = odeset('RelTol',1e-15,'AbsTol',1e-15);
    cfg.log10EpsilonBounds = [-3 3];
    cfg.log10LambdaBounds = [-14 -8];
    cfg.initialGridSize = [9 7];
    cfg.refinementGridSize = [7 7];
    cfg.maximumGridLevels = 5;
    cfg.minimumGridLevels = 3;
    cfg.targetLog10Spacing = .015;
    cfg.relativeImprovementTolerance = 1e-4;
    cfg.stagnantLevelsToStop = 2;
end

function afterBurnin = burnInitialCondition(odefun,initial,cfg)
    [~,burn] = ode45(odefun,[1e-6 1 cfg.burninTime],initial,cfg.odeOptions);
    afterBurnin = burn(end,:).';
end
