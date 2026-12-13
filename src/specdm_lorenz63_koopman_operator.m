function [Kmetric,Xraw] = specdm_lorenz63_koopman_operator(trainingRaw,kernelType,selected)

    kernelType = upper(string(kernelType));
    trainingRaw = double(trainingRaw);
    numberOfTrainingPoints = size(trainingRaw,1)-1;
    if size(trainingRaw,2) ~= 3 || numberOfTrainingPoints < 1
        error('SpecDM:LorenzOperatorData', ...
            'trainingRaw must contain M+1 Lorenz-63 snapshots.');
    end
    if ~all(isfield(selected,{'epsilon','lambda'}))
        error('SpecDM:LorenzOperatorParameters', ...
            'selected must contain epsilon and lambda.');
    end

    Xraw = trainingRaw(1:end-1,:);
    Yraw = trainingRaw(2:end,:);
    stateMean = mean(Xraw,1);
    X = Xraw-stateMean;
    Y = Yraw-stateMean;
    distanceScaleSquared = max(specdm_pairwise_sqdist(X,X),[],'all');
    base = specdm_kernel_base(X,selected.epsilon,kernelType, ...
        distanceScaleSquared);
    G = base.G0+selected.lambda*eye(numberOfTrainingPoints);
    G = .5*(G+G.');
    A = specdm_kernel_query(base,Y);
    if numberOfTrainingPoints > 1
        shiftIndex = sub2ind([numberOfTrainingPoints numberOfTrainingPoints], ...
            (1:numberOfTrainingPoints-1).',(2:numberOfTrainingPoints).');
        A(shiftIndex) = A(shiftIndex)+selected.lambda;
    end
    clear base X Y Yraw;

    [L,p] = chol(G,'lower');
    if p ~= 0
        error('SpecDM:LorenzOperatorCholesky', ...
            'G_lambda failed Cholesky at pivot %d.',p);
    end
    clear G;
    Kmetric = (A/L.')/L;
end
