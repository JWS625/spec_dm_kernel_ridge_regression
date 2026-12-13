function selected = specdm_lorenz63_validate(numberOfTrainingPoints,kernelType,trialID)

    if nargin < 3, trialID = 1; end
    kernelType = upper(string(kernelType));
    data = specdm_lorenz63_data(numberOfTrainingPoints,trialID,"validation");
    cfg = data.cfg;
    state = struct('epsilonBounds',cfg.log10EpsilonBounds, ...
        'lambdaBounds',cfg.log10LambdaBounds,'bestScore',-Inf, ...
        'stagnantLevels',0,'history',zeros(0,6));

    for level = 1:cfg.maximumGridLevels
        if level == 1
            gridSize = cfg.initialGridSize;
        else
            gridSize = cfg.refinementGridSize;
        end
        logEpsilon = linspace(state.epsilonBounds(1),state.epsilonBounds(2), ...
            gridSize(1));
        logLambda = linspace(state.lambdaBounds(1),state.lambdaBounds(2), ...
            gridSize(2));
        fprintf('\nLorenz-63 %s validation level %d\n',kernelType,level);
        for ie = 1:numel(logEpsilon)
            base = specdm_kernel_base(data.sample.X,10^logEpsilon(ie), ...
                kernelType,data.sample.distanceScaleSquared);
            for il = 1:numel(logLambda)
                le = logEpsilon(ie);
                ll = logLambda(il);
                old = find(abs(state.history(:,1)-le) <= 1e-13 & ...
                    abs(state.history(:,2)-ll) <= 1e-13,1);
                if isempty(old)
                    metrics = evaluateCandidate(data,base,10^ll);
                    state.history(end+1,:) = [le,ll,metrics.feasible, ...
                        metrics.meanVpt,metrics.minimumVpt, ...
                        metrics.oneStepNrmse];
                    fprintf('  log10(epsilon)=% .6f, log10(lambda)=% .6f, VPT=%.6f\n', ...
                        le,ll,metrics.meanVpt);
                end
            end
        end
        best = selectBest(state.history);
        epsilonSpacing = gridSpacing(logEpsilon);
        lambdaSpacing = gridSpacing(logLambda);
        if isfinite(state.bestScore)
            improvement = (best.meanVpt-state.bestScore)/max(abs(state.bestScore),eps);
        else
            improvement = Inf;
        end
        if level > 1 && improvement <= cfg.relativeImprovementTolerance
            state.stagnantLevels = state.stagnantLevels+1;
        else
            state.stagnantLevels = 0;
        end
        state.bestScore = best.meanVpt;
        spacing = max(epsilonSpacing,lambdaSpacing);
        stop = spacing <= cfg.targetLog10Spacing || ...
            (level >= cfg.minimumGridLevels && ...
            state.stagnantLevels >= cfg.stagnantLevelsToStop && spacing <= .05) || ...
            level >= cfg.maximumGridLevels;
        if stop
            break;
        end
        state.epsilonBounds = refine(best.logEpsilon,epsilonSpacing, ...
            cfg.log10EpsilonBounds);
        state.lambdaBounds = refine(best.logLambda,lambdaSpacing, ...
            cfg.log10LambdaBounds);
    end

    base = specdm_kernel_base(data.sample.X,10^best.logEpsilon,kernelType, ...
        data.sample.distanceScaleSquared);
    metrics = evaluateCandidate(data,base,10^best.logLambda);
    if ~metrics.feasible
        error('SpecDM:LorenzValidation','The selected candidate did not reproduce.');
    end
    selected = struct('epsilon',10^best.logEpsilon,'lambda',10^best.logLambda, ...
        'optimalValidationMetric',metrics.meanVpt);
end

function metrics = evaluateCandidate(data,base,lambda)
    metrics = struct('feasible',false,'meanVpt',-Inf,'minimumVpt',-Inf, ...
        'oneStepNrmse',Inf);
    try
        sample = data.sample;
        model = specdm_fit_direct_krr_from_base(base,sample.Y,lambda);
        truth = data.validationRaw-sample.stateMean;
        starts = data.cfg.validationStartSteps+1;
        current = truth(starts,:);
        errors = Inf(numel(starts),data.cfg.validationHorizon);
        for step = 1:data.cfg.validationHorizon
            current = real(specdm_predict_direct_krr(model,current));
            target = truth(starts+step,:);
            invalid = any(~isfinite(current),2) | ...
                max(abs(current),[],2) > data.cfg.absoluteStateLimit;
            errors(:,step) = sqrt(mean(((current-target)./data.referenceStd).^2,2));
            errors(invalid,step) = Inf;
        end
        vptSteps = data.cfg.validationHorizon*ones(numel(starts),1);
        for row = 1:numel(starts)
            crossed = find(errors(row,:) > data.cfg.vptThreshold,1);
            if ~isempty(crossed)
                vptSteps(row) = crossed-1;
            end
        end
        vpt = vptSteps*data.cfg.dt*data.cfg.lyapunovExponent;
        metrics.feasible = all(isfinite(vpt));
        metrics.meanVpt = mean(vpt);
        metrics.minimumVpt = min(vpt);
        metrics.oneStepNrmse = mean(errors(:,1));
    catch ME
        fprintf(2,'  candidate failed [%s]: %s\n',ME.identifier,ME.message);
    end
end

function best = selectBest(history)
    rows = history(history(:,3) == 1 & isfinite(history(:,4)),:);
    if isempty(rows)
        error('SpecDM:LorenzValidation','No feasible validation candidate was found.');
    end
    target = max(rows(:,4));
    rows = rows(abs(rows(:,4)-target) <= 1e-12*max(1,abs(target)),:);
    target = max(rows(:,5));
    rows = rows(abs(rows(:,5)-target) <= 1e-12*max(1,abs(target)),:);
    target = min(rows(:,6));
    rows = rows(abs(rows(:,6)-target) <= 1e-12*max(1,abs(target)),:);
    best = struct('logEpsilon',rows(1,1),'logLambda',rows(1,2), ...
        'meanVpt',rows(1,4));
end

function spacing = gridSpacing(values)
    if numel(values) < 2
        spacing = 0;
    else
        spacing = max(diff(values));
    end
end

function bounds = refine(center,spacing,globalBounds)
    bounds = [max(globalBounds(1),center-spacing), ...
        min(globalBounds(2),center+spacing)];
end
