function data = specdm_ppplate_data( ...
    numberOfTrainingPoints,dataDirectory,mode,allocationCase)
    arguments
        numberOfTrainingPoints (1,1) double {mustBeInteger,mustBePositive}
        dataDirectory (1,:) char
        mode (1,1) string
        allocationCase (1,1) double {mustBeInteger,mustBePositive}
    end
    if allocationCase > 5
        error('SpecDM:PlateAllocationCase', ...
            'allocationCase must be an integer from 1 to 5.');
    end
    developmentPhases = [0 30 45 60 90 120 150 180 210 225 240 270 300 315 330];
    validationFolds = {[45 225 315],[0 120 240],[30 150 270], ...
        [60 180 300],[90 210 330]};
    validationPhases = validationFolds{allocationCase};
    trainingPhases = setdiff(developmentPhases,validationPhases,'stable');
    maximumPairs = numel(trainingPhases)*199;
    if numberOfTrainingPoints > maximumPairs
        error('SpecDM:PlateTrainingPointCount', ...
            'At most %d genuine transition pairs are available.',maximumPairs);
    end
    N = 200;
    Ntrun = 200;
    remaining = numberOfTrainingPoints;
    trainRaw = cell(numel(trainingPhases),1);
    trainPhasesUsed = zeros(numel(trainingPhases),1);
    trajectoryCount = 0;
    for phase = trainingPhases
        if remaining == 0, break; end
        pairCount = min(N-1,remaining);
        trajectoryCount = trajectoryCount+1;
        trainRaw{trajectoryCount} = readPhase(dataDirectory,phase,Ntrun,pairCount+1);
        trainPhasesUsed(trajectoryCount) = phase;
        remaining = remaining-pairCount;
    end
    trainRaw = trainRaw(1:trajectoryCount);
    trainPhasesUsed = trainPhasesUsed(1:trajectoryCount);
    prep = preprocessTraining(trainRaw,.991);

    validationReduced = [];
    if mode == "validation"
        validationRaw = cell(numel(validationPhases),1);
        for index = 1:numel(validationPhases)
            validationRaw{index} = readPhase(dataDirectory, ...
                validationPhases(index),Ntrun,N);
        end
        validationReduced = reduceTrajectories(validationRaw,prep);
    end

    testRaw = [];
    testReduced = [];
    if mode == "test"
        testRaw = readPhase(dataDirectory,135,Ntrun,801);
        testReduced = reduceOne(testRaw,prep);
    end
    data = struct('trainPhases',trainPhasesUsed, ...
        'validationPhases',validationPhases,'prep',prep, ...
        'validationReduced',validationReduced,'testRaw',testRaw, ...
        'testReduced',testReduced,'dt',.1);
end

function raw = readPhase(dataDirectory,phase,Ntrun,count)
    path = fullfile(dataDirectory,sprintf( ...
        'omega_cube_phaseA_0_phaseH_%d.npy',phase));
    if ~isfile(path), error('SpecDM:PlatePhaseFile','Missing %s.',path); end
    fprintf('Reading phase %d, snapshots %d:%d.\n',phase,Ntrun+1,Ntrun+count);
    raw = specdm_read_npy_time_block(path,Ntrun+1,count);
end

function prep = preprocessTraining(trainRaw,energyKeep)
    lengths = cellfun(@(x)size(x,1),trainRaw);
    stack = double(vertcat(trainRaw{:}));
    stateMean = mean(stack,1);
    [U,S,V] = svd(stack-stateMean,'econ');
    singularValues = diag(S);
    energy = cumsum(singularValues.^2);
    r = find(energy/energy(end) >= energyKeep,1);
    sr = singularValues(1:r);
    srNorm = sr/sr(1);
    Vr = V(:,1:r);
    reducedStack = U(:,1:r)*diag(srNorm);
    reduced = cell(numel(trainRaw),1);
    offset = 0;
    for index = 1:numel(trainRaw)
        rows = offset+(1:lengths(index));
        reduced{index} = reducedStack(rows,:);
        offset = offset+lengths(index);
    end
    X = zeros(sum(lengths-1),r);
    Y = zeros(size(X));
    pairLengths = lengths-1;
    offset = 0;
    for index = 1:numel(reduced)
        rows = offset+(1:pairLengths(index));
        X(rows,:) = reduced{index}(1:end-1,:);
        Y(rows,:) = reduced{index}(2:end,:);
        offset = offset+pairLengths(index);
    end
    prep = struct('stateMean',stateMean,'Vr',Vr,'sr',sr, ...
        'srNorm',srNorm,'r',r,'pairLengths',pairLengths,'X',X,'Y',Y);
end

function reduced = reduceTrajectories(raw,prep)
    T = size(raw{1},1);
    reduced = zeros(T,numel(raw),prep.r);
    for index = 1:numel(raw)
        reduced(:,index,:) = reduceOne(raw{index},prep);
    end
end

function reduced = reduceOne(raw,prep)
    scale = prep.srNorm./prep.sr;
    reduced = (double(raw)-prep.stateMean)*prep.Vr*diag(scale);
end
