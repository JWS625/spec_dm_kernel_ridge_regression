function result = specdm_lorenz63_test(numberOfTrainingPoints,kernelType,selected,trialID,testSegmentsRaw, predictionMode)

    data = specdm_lorenz63_data(numberOfTrainingPoints,trialID,"training");
    sample = data.sample;
    model = specdm_fit_lorenz63_model(sample.X,sample.Y,selected, ...
        kernelType,sample.distanceScaleSquared,predictionMode);
    assert(ndims(testSegmentsRaw)==3 && size(testSegmentsRaw,2)==3, ...
        'The fixed Lorenz test bank must have size trajectories-by-3-by-time.');

    numberOfTrajectories = size(testSegmentsRaw,1);
    numberOfSnapshots = size(testSegmentsRaw,3);
    truth = testSegmentsRaw-reshape(sample.stateMean,1,3,1);
    predictionMode = lower(string(predictionMode));

    if predictionMode=="recursive"
        originIndex = 1;
        numberOfTransitions = numberOfSnapshots-1;
        current = truth(:,:,originIndex);
        vptSteps = numberOfTransitions*ones(numberOfTrajectories,1);
        censored = true(numberOfTrajectories,1);
        active = true(numberOfTrajectories,1);
        for step = 1:numberOfTransitions
            activeIndex = find(active);
            if isempty(activeIndex), break; end
            next = real(specdm_predict_lorenz63_model( ...
                model,current(activeIndex,:)));
            target = reshape(truth(activeIndex,:,originIndex+step),[],3);
            invalid = any(~isfinite(next),2) | ...
                max(abs(next),[],2)>data.cfg.absoluteStateLimit;
            errorNow = sqrt(mean(((next-target)./data.referenceStd).^2,2));
            errorNow(invalid | ~isfinite(errorNow)) = inf;
            crossed = errorNow>data.cfg.vptThreshold;
            if any(crossed)
                crossedIndex = activeIndex(crossed);
                vptSteps(crossedIndex) = step-1;
                censored(crossedIndex) = false;
                active(crossedIndex) = false;
            end
            next(invalid,:) = 0;
            current(activeIndex,:) = next;
        end

        truthRepresentative = reshape(truth(1,:,:),3,[]).';
        predictionRepresentative = nan(size(truthRepresentative));
        predictionRepresentative(1,:) = truthRepresentative(1,:);
        for step = 2:numberOfSnapshots
            next = real(specdm_predict_lorenz63_model( ...
                model,predictionRepresentative(step-1,:)));
            if any(~isfinite(next)) || ...
                    max(abs(next))>data.cfg.absoluteStateLimit
                break;
            end
            predictionRepresentative(step,:) = next;
        end
        errorByTime = sqrt(mean(((predictionRepresentative- ...
            truthRepresentative)./data.referenceStd).^2,2));
    else
        originIndex = 100;
        assert(numberOfSnapshots==485, ...
            'The delay-aligned linear comparison requires 485 snapshots.');
        numberOfTransitions = numberOfSnapshots-originIndex;
        initial = truth(:,:,originIndex);
        lifted = specdm_lift_lorenz63_model(model,initial);
        useObservableDecoder = ismember(model.pipeline, ...
            ["kostic_pcr","kostic_krr"]);
        if useObservableDecoder
            coefficient = model.observableDecoder;
        else
            coefficient = model.decoder;
        end
        vptSteps = numberOfTransitions*ones(numberOfTrajectories,1);
        censored = true(numberOfTrajectories,1);
        active = true(numberOfTrajectories,1);
        truthRepresentative = reshape( ...
            truth(1,:,originIndex:end),3,[]).';
        predictionRepresentative = nan(size(truthRepresentative));
        predictionRepresentative(1,:) = truthRepresentative(1,:);
        errorByTime = inf(numberOfTransitions+1,1);
        errorByTime(1) = 0;
        for step = 1:numberOfTransitions
            if ~useObservableDecoder || step>1
                coefficient = specdm_apply_lorenz63_operator( ...
                    model,coefficient);
            end
            next = lifted*coefficient;
            target = reshape(truth(:,:,originIndex+step),[],3);
            invalid = any(~isfinite(next),2) | ...
                max(abs(next),[],2)>data.cfg.absoluteStateLimit;
            errorNow = sqrt(mean(((next-target)./data.referenceStd).^2,2));
            errorNow(invalid | ~isfinite(errorNow)) = inf;
            crossed = active & errorNow>data.cfg.vptThreshold;
            vptSteps(crossed) = step-1;
            censored(crossed) = false;
            active(crossed) = false;
            if ~invalid(1)
                predictionRepresentative(step+1,:) = next(1,:);
            end
            errorByTime(step+1) = errorNow(1);
        end
    end

    time = (0:numberOfTransitions)'*data.cfg.dt;
    lyapunovTime = time*data.cfg.lyapunovExponent;
    vptLyapunovTimeByTrajectory = ...
        vptSteps*data.cfg.dt*data.cfg.lyapunovExponent;
    modelSummary = struct('pipeline',model.pipeline, ...
        'predictionMode',model.predictionMode, ...
        'propagation',model.propagation,'rank',model.rank, ...
        'isometryDefect',model.isometryDefect, ...
        'isometryDimension',model.isometryDimension);
    result = struct('time',time,'lyapunovTime',lyapunovTime, ...
        'truth',truthRepresentative+sample.stateMean, ...
        'prediction',predictionRepresentative+sample.stateMean, ...
        'normalizedError',errorByTime,'vptLyapunovTime', ...
        mean(vptLyapunovTimeByTrajectory), ...
        'vptLyapunovTimeByTrajectory',vptLyapunovTimeByTrajectory, ...
        'censored',censored,'testTrajectoryCount',numberOfTrajectories, ...
        'testHorizonSteps',numberOfTransitions, ...
        'testOriginSnapshot',originIndex,'predictionMode',predictionMode, ...
        'isometryDefect',model.isometryDefect, ...
        'isometryDimension',model.isometryDimension, ...
        'model',modelSummary);
end
