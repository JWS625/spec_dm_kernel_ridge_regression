function result = specdm_ppplate_test( ...
    allocationCase,kernelType,selected,dataDirectory,predictionMode)
    numberOfTrainingPoints = 12*199;
    data = specdm_ppplate_data( ...
        numberOfTrainingPoints,dataDirectory,"test",allocationCase);
    prep = data.prep;
    predictionMode = lower(string(predictionMode));
    if predictionMode~="recursive" && predictionMode~="linear"
        error('SpecDM:PlatePredictionMode', ...
            'predictionMode must be "recursive" or "linear".');
    end

    model = fitModel(prep,selected,kernelType,predictionMode);
    truth = data.testReduced;
    prediction = nan(size(truth));
    prediction(1,:) = truth(1,:);

    if predictionMode == "recursive"
        for snapshot = 2:size(prediction,1)
            value = recursiveStep(model,prediction(snapshot-1,:));
            value = real(value);
            if any(~isfinite(value)) || max(abs(value)) > 1e12, break; end
            prediction(snapshot,:) = value;
        end
    else
        [V,zeta] = eig(model.operator,'vector');
        initialLift = lift(model,truth(1,:));
        modalInitial = initialLift*V;
        if model.pipeline=="kostic_pcr" || model.pipeline=="kostic_krr"
            modalDecoder = V\model.decoderY;
            exponentOffset = -1;
        else
            modalDecoder = V\model.decoderX;
            exponentOffset = 0;
        end
        for transition = 1:size(prediction,1)-1
            exponent = transition+exponentOffset;
            value = real((modalInitial.*(zeta.'.^exponent))*modalDecoder);
            if any(~isfinite(value)) || max(abs(value)) > 1e12, break; end
            prediction(transition+1,:) = value;
        end
    end

    reducedLocalNrmse = sqrt(sum(abs(prediction-truth).^2,2))./ ...
        max(sqrt(sum(abs(truth).^2,2)),eps);
    inverseScale = prep.sr./prep.srNorm;
    physicalLocalNrmse = inf(size(prediction,1),1);
    for first = 1:12:size(prediction,1)
        rows = first:min(first+11,size(prediction,1));
        valid = all(isfinite(prediction(rows,:)),2);
        if any(valid)
            selectedRows = rows(valid);
            reconstructed = prediction(selectedRows,:)*diag(inverseScale)* ...
                prep.Vr'+prep.stateMean;
            difference = reconstructed-data.testRaw(selectedRows,:);
            physicalLocalNrmse(selectedRows) = sqrt(sum(difference.^2,2))./ ...
                max(sqrt(sum(data.testRaw(selectedRows,:).^2,2)),eps);
        end
    end
    reducedLocalNrmse(1) = 0;
    physicalLocalNrmse(1) = 0;
    modelSummary = struct('pipeline',model.pipeline,'kind',model.kind, ...
        'rank',model.rank,'propagation',model.propagation, ...
        'isometryDefect',model.isometryDefect, ...
        'isometryDimension',model.isometryDimension);
    result = struct('time',(0:size(prediction,1)-1)'*data.dt, ...
        'truthReduced',truth,'predictionReduced',prediction, ...
        'reducedLocalNrmse',reducedLocalNrmse, ...
        'physicalLocalNrmse',physicalLocalNrmse, ...
        'meanPhysicalLocalNrmse',mean(physicalLocalNrmse), ...
        'podOrder',prep.r, ...
        'isometryDefect',model.isometryDefect, ...
        'isometryDimension',model.isometryDimension, ...
        'allocationCase',allocationCase,'trainingPhases',data.trainPhases, ...
        'validationPhases',data.validationPhases, ...
        'predictionMode',predictionMode,'model',modelSummary);
end

function model = fitModel(prep,selected,kernelType,predictionMode)
    pipeline = string(selected.pipeline);
    base = specdm_kernel_base(prep.X,selected.epsilon,kernelType,1);
    A0 = specdm_kernel_query(base,prep.Y);

    if pipeline=="proposed_joint_vpt" || pipeline=="kostic_krr"
        n = size(prep.X,1);
        G = .5*(base.G0+base.G0.')+selected.lambda*eye(n);
        [L,p] = chol(G,'lower');
        if p ~= 0
            error('SpecDM:PlateTestCholesky', ...
                'G_lambda failed at pivot %d.',p);
        end
        if pipeline == "proposed_joint_vpt"
            A = A0+selected.lambda*specdm_ppplate_shift(prep.pairLengths);
        else
            A = A0;
        end
        operator = L\(A/L.');
        metricOperator = (A/L.')/L;
        model = struct('base',base,'pipeline',pipeline,'kind',"ridge", ...
            'rank',n,'L',L,'operator',operator, ...
            'decoderX',L\prep.X,'decoderY',L\prep.Y, ...
            'directCoefficient',L.'\(L\prep.Y), ...
            'isometryDefect',isometryDefect(metricOperator), ...
            'isometryDimension',n);
    else
        if pipeline~="pan_kdmd" && pipeline~="kostic_pcr" && ...
                pipeline~="philipp_kedmd"
            error('SpecDM:PlateModel','Unknown plate model pipeline: %s.',pipeline);
        end
        G = .5*(base.G0+base.G0.');
        [Q,gamma] = eig(G,'vector');
        [gamma,index] = sort(real(gamma),'descend');
        Q = Q(:,index);
        tolerance = 10*numel(gamma)*eps*max(gamma(1),1);
        if min(gamma) < -tolerance
            error('SpecDM:GramIndefinite', ...
                'Gram minimum %.3e is below tolerance %.3e.', ...
                min(gamma),tolerance);
        end
        keep = gamma>tolerance;
        Q = Q(:,keep);
        gamma = gamma(keep);
        rank = selected.rank;
        if rank>numel(gamma)
            error('SpecDM:PlateRank', ...
                'Requested rank %d exceeds numerical rank %d.', ...
                rank,numel(gamma));
        end
        Q = Q(:,1:rank);
        sigma = sqrt(gamma(1:rank));
        liftBasis = Q./sigma.';
        operator = (Q.'*A0*Q)./(sigma*sigma.');
        metricOperator = (sigma.*operator)./sigma.';
        model = struct('base',base,'pipeline',pipeline, ...
            'kind',"truncated",'rank',rank,'liftBasis',liftBasis, ...
            'operator',operator,'decoderX',(Q.'*prep.X)./sigma, ...
            'decoderY',(Q.'*prep.Y)./sigma, ...
            'isometryDefect',isometryDefect(metricOperator), ...
            'isometryDimension',rank);
    end

    if predictionMode == "linear"
        if pipeline=="kostic_pcr" || pipeline=="kostic_krr"
            model.propagation = "linear_kostic_observable";
        else
            model.propagation = "linear_lifted";
        end
    elseif pipeline=="proposed_joint_vpt" || pipeline=="kostic_krr"
        model.propagation = "recursive_direct_krr";
    elseif pipeline=="kostic_pcr"
        model.propagation = "recursive_kostic_observable";
    else
        model.propagation = "recursive_state";
    end
end

function value = isometryDefect(metricOperator)
    dimension = size(metricOperator,1);
    difference = metricOperator'*metricOperator;
    difference(1:dimension+1:end) = difference(1:dimension+1:end)-1;
    value = norm(difference,'fro')/sqrt(dimension);
end

function value = recursiveStep(model,query)
    K = specdm_kernel_query(model.base,query);
    if model.pipeline=="proposed_joint_vpt" || model.pipeline=="kostic_krr"
        value = K*model.directCoefficient;
    elseif model.pipeline=="kostic_pcr"
        value = (K*model.liftBasis)*model.decoderY;
    else
        value = (K*model.liftBasis)*model.operator*model.decoderX;
    end
end

function value = lift(model,query)
    K = specdm_kernel_query(model.base,query);
    if model.kind == "ridge"
        value = K/model.L.';
    else
        value = K*model.liftBasis;
    end
end
