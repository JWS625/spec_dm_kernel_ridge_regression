function model = specdm_fit_lorenz63_model(X,Y,selected,kernelType,distanceScaleSquared,predictionMode)
    
    pipeline = string(selected.pipeline);
    predictionMode = lower(string(predictionMode));
    if predictionMode~="recursive" && predictionMode~="linear"
        error('SpecDM:LorenzPredictionMode', ...
            'predictionMode must be "recursive" or "linear".');
    end
    base = specdm_kernel_base(X,selected.epsilon,kernelType, ...
        distanceScaleSquared);

    if pipeline=="proposed_joint_vpt" || pipeline=="kostic_krr"
        if predictionMode=="recursive"
            model = specdm_fit_direct_krr_from_base(base,Y,selected.lambda);
            A = specdm_kernel_query(base,Y);
            if pipeline=="proposed_joint_vpt"
                numberOfTrainingPoints = size(X,1);
                shift = sparse(1:numberOfTrainingPoints-1, ...
                    2:numberOfTrainingPoints,ones(numberOfTrainingPoints-1,1), ...
                    numberOfTrainingPoints,numberOfTrainingPoints);
                A = A+selected.lambda*shift;
            end
            coordinateOperator = model.L\(A/model.L.');
            metricOperator = model.L*coordinateOperator/model.L;
            model.pipeline = pipeline;
            model.predictionMode = predictionMode;
            model.propagation = "recursive_direct_krr";
            model.rank = size(X,1);
            model.isometryDefect = empiricalIsometryDefect(metricOperator);
            model.isometryDimension = size(metricOperator,1);
            return
        end

        A0 = specdm_kernel_query(base,Y);
        numberOfTrainingPoints = size(X,1);
        G = base.G0+selected.lambda*eye(numberOfTrainingPoints);
        [L,p] = chol(G,'lower');
        if p~=0
            error('SpecDM:Cholesky','G_lambda failed Cholesky at pivot %d.',p);
        end
        if pipeline=="proposed_joint_vpt"
            shift = sparse(1:numberOfTrainingPoints-1, ...
                2:numberOfTrainingPoints,ones(numberOfTrainingPoints-1,1), ...
                numberOfTrainingPoints,numberOfTrainingPoints);
            A = A0+selected.lambda*shift;
            propagation = "linear_lifted";
            observableDecoder = zeros(0,size(Y,2));
        else
            A = A0;
            propagation = "linear_kostic_observable";
            observableDecoder = L\Y;
        end
        coordinateOperator = L\(A/L.');
        metricOperator = L*coordinateOperator/L;
        model = struct('base',base,'pipeline',pipeline, ...
            'predictionMode',predictionMode,'propagation',propagation, ...
            'rank',numberOfTrainingPoints, ...
            'kind',"ridge",'L',L,'A',A,'decoder',L\X, ...
            'observableDecoder',observableDecoder, ...
            'isometryDefect',empiricalIsometryDefect(metricOperator), ...
            'isometryDimension',numberOfTrainingPoints);
        return
    end

    if pipeline~="kostic_pcr" && pipeline~="pan_kdmd" && ...
            pipeline~="philipp_kedmd"
        error('SpecDM:LorenzModel', ...
            'Unknown Lorenz model pipeline: %s.',pipeline);
    end

    A0 = specdm_kernel_query(base,Y);
    Gs = .5*(base.G0+base.G0.');
    [Q,gamma] = eig(Gs,'vector');
    [gamma,index] = sort(real(gamma),'descend');
    Q = Q(:,index);
    gammaMaximum = max(gamma(1),1);
    tolerance = 10*size(Gs,1)*eps*gammaMaximum;
    if min(gamma)<-tolerance
        error('SpecDM:GramIndefinite', ...
            'Gram minimum eigenvalue %.3e is below -tol %.3e.', ...
            min(gamma),tolerance);
    end
    keep = gamma>tolerance;
    Q = Q(:,keep);
    gamma = gamma(keep);
    numericalRank = numel(gamma);
    rank = selected.rank;
    if ~(isscalar(rank) && isfinite(rank) && rank==fix(rank) && rank>=1)
        error('SpecDM:TruncationRank', ...
            'The truncation rank must be a positive integer.');
    end
    if rank>numericalRank
        error('SpecDM:TruncationRank', ...
            'Requested rank %d exceeds numerical rank %d.',rank,numericalRank);
    end
    Q = Q(:,1:rank);
    gamma = gamma(1:rank);
    sigma = sqrt(gamma);
    liftBasis = Q./sigma.';
    operator = (Q.'*A0*Q)./(sigma*sigma.');
    decoder = (Q.'*X)./sigma;
    observableDecoder = (Q.'*Y)./sigma;
    recursiveCoefficient = liftBasis*operator*decoder;
    metricOperator = (sigma.*operator)./sigma.';

    if pipeline=="kostic_pcr"
        if predictionMode=="recursive"
            propagation = "recursive_kostic_observable";
        else
            propagation = "linear_kostic_observable";
        end
    elseif predictionMode=="recursive"
        propagation = "recursive_state";
    else
        propagation = "linear_lifted";
    end
    model = struct('base',base,'pipeline',pipeline, ...
        'predictionMode',predictionMode,'propagation',propagation, ...
        'rank',rank,'kind',"truncated", ...
        'liftBasis',liftBasis,'operator',operator,'decoder',decoder, ...
        'observableDecoder',observableDecoder, ...
        'recursiveCoefficient',recursiveCoefficient, ...
        'isometryDefect',empiricalIsometryDefect(metricOperator), ...
        'isometryDimension',rank);
end

function value = empiricalIsometryDefect(metricOperator)
    numberOfCoordinates = size(metricOperator,1);
    value = norm(metricOperator'*metricOperator- ...
        eye(numberOfCoordinates),'fro')/sqrt(numberOfCoordinates);
end
