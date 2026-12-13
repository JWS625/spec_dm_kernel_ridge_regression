function [bestParams,bestLoss] = krr_grid_validation(prep,dataVal,epsRange,lamRange,wfun,predHorizon,gridCfg)
    %   KRR_GRID_VALIDATION Deterministic coarse-to-fine DMKRR validation.
    %   The POD reduction is supplied by the flat-plate data preparation.
    %   Epsilon and lambda are selected jointly by deterministic grid refinement.

    validateInputs(prep,dataVal,epsRange,lamRange,predHorizon);
    gridCfg = completeGridConfig(gridCfg);

    D2trainX = specdm_pairwise_sqdist(prep.X,prep.X);
    fprintf('\nUsing precomputed POD coordinates.\n');
    fprintf('Retained POD order: %d\n',size(prep.X,2));
    fprintf('Training trajectory states: %d; X-state pairs: %d\n', ...
        sum(prep.pairLengths+1),size(prep.X,1));
    fprintf('Validation rollout horizon: %d snapshots.\n', ...
        min(predHorizon,size(dataVal,1)));

    state = initializeState();
    state = runMultibasinSearch(state,prep,dataVal,D2trainX,wfun, ...
        predHorizon,epsRange,lamRange,gridCfg);

    bestTheta = [state.best_log10_epsilon;state.best_log10_lambda];
    [bestLoss,finalOK,finalStatus] = evaluateCandidate( ...
        bestTheta,prep,dataVal,D2trainX,wfun,predHorizon,gridCfg);
    if ~finalOK
        error('PitchingPlungingGrid:BestCandidateRecheck', ...
            'Final reevaluation failed: %s',finalStatus);
    end

    bestParams = struct('epsilon',10^bestTheta(1), ...
        'lambda',10^bestTheta(2));

    fprintf('\nSelected grid point: epsilon %.10e, lambda %.10e, loss %.10e.\n', ...
        bestParams.epsilon,bestParams.lambda,bestLoss);
    if isOnBoundary(bestTheta(1),epsRange) || ...
            isOnBoundary(bestTheta(2),lamRange)
        fprintf(2,['WARNING: the selected point is on a global search boundary; ', ...
            'consider widening that range.\n']);
    end
end

function validateInputs(prep,dataVal,epsRange,lamRange,predHorizon)
    required = {'X','Y','pairLengths'};
    if ~isstruct(prep) || ~all(isfield(prep,required))
        error('PitchingPlungingGrid:TrainingInput', ...
            'prep must contain X, Y, and pairLengths.');
    end
    if ~ismatrix(prep.X) || isempty(prep.X) || ...
            ~isequal(size(prep.X),size(prep.Y)) || ...
            any(~isfinite(prep.X(:))) || any(~isfinite(prep.Y(:)))
        error('PitchingPlungingGrid:TrainingInput', ...
            'The reduced training-pair matrices must be finite and equally sized.');
    end
    pairLengths = prep.pairLengths(:);
    if isempty(pairLengths) || any(pairLengths < 1) || ...
            any(pairLengths ~= floor(pairLengths)) || ...
            sum(pairLengths) ~= size(prep.X,1)
        error('PitchingPlungingGrid:TrainingInput', ...
            'pairLengths is inconsistent with the reduced training pairs.');
    end
    if ~isnumeric(dataVal) || size(dataVal,1) < 2 || ...
            size(dataVal,2) < 1 || size(dataVal,3) ~= size(prep.X,2) || ...
            any(~isfinite(dataVal(:)))
        error('PitchingPlungingGrid:ValidationInput', ...
            'dataVal must contain finite reduced validation trajectories.');
    end
    if numel(epsRange) ~= 2 || any(~isfinite(epsRange)) || ...
            epsRange(1) >= epsRange(2)
        error('PitchingPlungingGrid:EpsilonRange', ...
            'epsRange must contain increasing finite log10 bounds.');
    end
    if numel(lamRange) ~= 2 || any(~isfinite(lamRange)) || ...
            lamRange(1) >= lamRange(2)
        error('PitchingPlungingGrid:LambdaRange', ...
            'lamRange must contain increasing finite log10 bounds.');
    end
    if ~(isscalar(predHorizon) && predHorizon >= 2 && ...
            predHorizon == floor(predHorizon))
        error('PitchingPlungingGrid:PredictionHorizon', ...
            'predHorizon must be an integer of at least two snapshots.');
    end
end

function cfg = completeGridConfig(cfg)
    if isempty(cfg), cfg = struct(); end
    defaults = struct( ...
        'kernel_family','dm', ...
        'initial_grid_size',[9 7], ...
        'refinement_grid_size',[7 7], ...
        'maximum_grid_levels',5, ...
        'minimum_grid_levels',3, ...
        'target_log10_spacing',0.015, ...
        'active_basin_schedule',[4 4 3 2 2], ...
        'relative_basin_loss_tolerance',0.25, ...
        'minimum_basin_separation_cells',1.5, ...
        'basin_merge_spacing_factor',1.0, ...
        'maximum_unique_evaluations',inf, ...
        'absolute_state_limit',1e12);
    names = fieldnames(defaults);
    for ii = 1:numel(names)
        if ~isfield(cfg,names{ii}) || isempty(cfg.(names{ii}))
            cfg.(names{ii}) = defaults.(names{ii});
        end
    end
    if numel(cfg.initial_grid_size) ~= 2 || ...
            any(cfg.initial_grid_size < 2) || ...
            any(cfg.initial_grid_size ~= floor(cfg.initial_grid_size))
        error('PitchingPlungingGrid:InitialGridSize', ...
            'initial_grid_size must contain two integers of at least two.');
    end
    if numel(cfg.refinement_grid_size) ~= 2 || ...
            any(cfg.refinement_grid_size < 2) || ...
            any(cfg.refinement_grid_size ~= floor(cfg.refinement_grid_size))
        error('PitchingPlungingGrid:RefinementGridSize', ...
            'refinement_grid_size must contain two integers of at least two.');
    end
    if cfg.minimum_grid_levels > cfg.maximum_grid_levels || ...
            cfg.minimum_grid_levels < 1
        error('PitchingPlungingGrid:GridLevels', ...
            'Grid-level limits are inconsistent.');
    end
    validKernelFamilies = ["dm","rbf"];
    if ~any(string(cfg.kernel_family) == validKernelFamilies)
        error('PitchingPlungingGrid:KernelFamily', ...
            'kernel_family must be dm or rbf.');
    end
    if numel(cfg.active_basin_schedule) < cfg.maximum_grid_levels-1 || ...
            any(cfg.active_basin_schedule < 1) || ...
            any(cfg.active_basin_schedule ~= floor(cfg.active_basin_schedule))
        error('PitchingPlungingGrid:BasinSchedule', ...
            ['active_basin_schedule must provide a positive integer cap ', ...
            'for every refinement level.']);
    end
    if cfg.relative_basin_loss_tolerance < 0 || ...
            cfg.minimum_basin_separation_cells < 0 || ...
            cfg.basin_merge_spacing_factor < 0 || ...
            cfg.maximum_unique_evaluations < prod(cfg.initial_grid_size)
        error('PitchingPlungingGrid:MultibasinConfiguration', ...
            'Invalid multibasin pruning, separation, or budget setting.');
    end
end

function state = initializeState()
    state = struct();
    state.history = emptyGridHistory();
    state.best_log10_epsilon = NaN;
    state.best_log10_lambda = NaN;
    state.active_basins = struct([]);
end

function state = runMultibasinSearch(state,prep,dataVal,D2full,wfun, ...
        predHorizon,epsRange,lamRange,cfg)
    for level = 1:cfg.maximum_grid_levels
        if level == 1
            logEpsilon = linspace(epsRange(1),epsRange(2), ...
                cfg.initial_grid_size(1));
            logLambda = linspace(lamRange(1),lamRange(2), ...
                cfg.initial_grid_size(2));
            required = countNewGridPoints(logEpsilon,logLambda, ...
                state.history,zeros(0,2));
            if uniqueEvaluationCount(state.history)+required > ...
                    cfg.maximum_unique_evaluations
                error('PitchingPlungingGrid:InitialBudget', ...
                    'The initial grid exceeds maximum_unique_evaluations.');
            end
            fprintf(['\nMultibasin level 1: global log10(epsilon) [%g,%g] ', ...
                '(%d), log10(lambda) [%g,%g] (%d).\n'],epsRange(1), ...
                epsRange(2),numel(logEpsilon),lamRange(1),lamRange(2), ...
                numel(logLambda));
            state.history = evaluateGrid(logEpsilon,logLambda,level,0, ...
                state.history,prep,dataVal,D2full,wfun,predHorizon,cfg);
            epsilonSpacing = gridSpacing(logEpsilon);
            lambdaSpacing = gridSpacing(logLambda);
            basinCap = cfg.active_basin_schedule(1);
            state.active_basins = initialBasinSelection( ...
                state.history,level,logEpsilon,logLambda,epsilonSpacing, ...
                lambdaSpacing,epsRange,lamRange,basinCap,cfg);
            if isempty(state.active_basins)
                error('PitchingPlungingGrid:NoInitialBasin', ...
                    'The initial grid contains no feasible local basin.');
            end
            state = updateGlobalIncumbent(state);
            printActiveBasins(level,state.active_basins,state.history,cfg);
        else
            if isempty(state.active_basins)
                error('PitchingPlungingGrid:NoActiveBasin', ...
                    'No basin remains active at refinement level %d.',level);
            end
            required = countNewBasinPoints( ...
                state.active_basins,cfg.refinement_grid_size,state.history);
            evaluations = uniqueEvaluationCount(state.history);
            if evaluations+required > cfg.maximum_unique_evaluations
                fprintf(['Evaluation budget prevents starting level %d: ', ...
                    '%d completed + %d required > %d allowed.\n'],level, ...
                    evaluations,required,cfg.maximum_unique_evaluations);
                return;
            end

            proposals = struct([]);
            for ib = 1:numel(state.active_basins)
                basin = state.active_basins(ib);
                logEpsilon = refinementAxis(basin.epsilon_bounds, ...
                    basin.center_epsilon,cfg.refinement_grid_size(1));
                logLambda = refinementAxis(basin.lambda_bounds, ...
                    basin.center_lambda,cfg.refinement_grid_size(2));
                fprintf(['\nMultibasin level %d, basin %d: ', ...
                    'logeps [%g,%g], loglambda [%g,%g].\n'],level,basin.id, ...
                    basin.epsilon_bounds(1),basin.epsilon_bounds(2), ...
                    basin.lambda_bounds(1),basin.lambda_bounds(2));
                state.history = evaluateGrid(logEpsilon,logLambda,level, ...
                    basin.id,state.history,prep,dataVal,D2full,wfun,predHorizon,cfg);
                rows = state.history.level == level & ...
                    state.history.basin_id == basin.id & ...
                    state.history.feasible & isfinite(state.history.objective);
                index = find(rows);
                if isempty(index)
                    fprintf(2,'Basin %d produced no feasible candidates.\n',basin.id);
                    continue;
                end
                [bestObjective,location] = min(state.history.objective(index));
                bestIndex = index(location);
                bestLogEpsilon = state.history.log10_epsilon(bestIndex);
                bestLogLambda = state.history.log10_lambda(bestIndex);
                epsilonSpacing = gridSpacing(logEpsilon);
                lambdaSpacing = gridSpacing(logLambda);
                proposal = makeBasin(basin.id, ...
                    bestLogEpsilon,bestLogLambda,bestObjective, ...
                    epsilonSpacing,lambdaSpacing,epsRange,lamRange);
                proposals = appendStruct(proposals,proposal);
            end
            if isempty(proposals)
                error('PitchingPlungingGrid:AllBasinsFailed', ...
                    'Every basin failed at refinement level %d.',level);
            end
            basinCap = cfg.active_basin_schedule( ...
                min(level,numel(cfg.active_basin_schedule)));
            state.active_basins = mergeAndPruneBasins(proposals,basinCap,cfg);
            state = updateGlobalIncumbent(state);
            printActiveBasins(level,state.active_basins,state.history,cfg);
        end

        reachedTarget = level >= cfg.minimum_grid_levels && ...
            all(arrayfun(@(b) max(b.epsilon_spacing,b.lambda_spacing) <= ...
            cfg.target_log10_spacing,state.active_basins));
        reachedMaximum = level >= cfg.maximum_grid_levels;
        reachedBudget = uniqueEvaluationCount(state.history) >= ...
            cfg.maximum_unique_evaluations;
        if reachedTarget || reachedMaximum || reachedBudget
            return;
        end
    end
    error('PitchingPlungingGrid:MultibasinTermination', ...
        'Multibasin search ended without setting a completion state.');
end

function basins = initialBasinSelection(history,level,logEpsilon, ...
        logLambda,epsilonSpacing,lambdaSpacing,epsRange,lamRange,cap,cfg)
    lossGrid = inf(numel(logEpsilon),numel(logLambda));
    for ie = 1:numel(logEpsilon)
        for il = 1:numel(logLambda)
            row = find(history.level == level & history.basin_id == 0 & ...
                abs(history.log10_epsilon-logEpsilon(ie)) <= 1e-13 & ...
                abs(history.log10_lambda-logLambda(il)) <= 1e-13 & ...
                history.feasible & isfinite(history.objective),1,'first');
            if ~isempty(row), lossGrid(ie,il) = history.objective(row); end
        end
    end
    if ~any(isfinite(lossGrid(:)))
        basins = struct([]);
        return;
    end

    isLocal = false(size(lossGrid));
    for ie = 1:size(lossGrid,1)
        for il = 1:size(lossGrid,2)
            if ~isfinite(lossGrid(ie,il)), continue; end
            eRange = max(1,ie-1):min(size(lossGrid,1),ie+1);
            lRange = max(1,il-1):min(size(lossGrid,2),il+1);
            neighbors = lossGrid(eRange,lRange);
            neighbors(ie-eRange(1)+1,il-lRange(1)+1) = inf;
            isLocal(ie,il) = all(lossGrid(ie,il) <= neighbors(:));
        end
    end
    [candidateE,candidateL] = find(isLocal);
    candidateLoss = lossGrid(isLocal);
    [candidateLoss,order] = sort(candidateLoss,'ascend');
    candidateE = candidateE(order);
    candidateL = candidateL(order);
    globalBest = candidateLoss(1);
    lossLimit = globalBest+cfg.relative_basin_loss_tolerance* ...
        max(abs(globalBest),eps);

    basins = struct([]);
    selectedIndex = zeros(0,2);
    nextId = 1;
    for ii = 1:numel(candidateLoss)
        if candidateLoss(ii) > lossLimit || numel(basins) >= cap, break; end
        gridIndex = [candidateE(ii),candidateL(ii)];
        if ~isempty(selectedIndex)
            distance = sqrt(sum((selectedIndex-gridIndex).^2,2));
            if any(distance < cfg.minimum_basin_separation_cells), continue; end
        end
        basin = makeBasin(nextId,logEpsilon(candidateE(ii)), ...
            logLambda(candidateL(ii)),candidateLoss(ii),epsilonSpacing, ...
            lambdaSpacing,epsRange,lamRange);
        basins = appendStruct(basins,basin);
        selectedIndex(end+1,:) = gridIndex; %#ok<AGROW>
        nextId = nextId+1;
    end
end

function basin = makeBasin(id,centerEpsilon,centerLambda,objective, ...
        epsilonSpacing,lambdaSpacing,epsRange,lamRange)
    basin = struct('id',id, ...
        'center_epsilon',centerEpsilon,'center_lambda',centerLambda, ...
        'best_objective',objective,'epsilon_spacing',epsilonSpacing, ...
        'lambda_spacing',lambdaSpacing, ...
        'epsilon_bounds',refinedBounds(centerEpsilon,epsilonSpacing,epsRange), ...
        'lambda_bounds',refinedBounds(centerLambda,lambdaSpacing,lamRange));
end

function selected = mergeAndPruneBasins(proposals,cap,cfg)
    [~,order] = sort([proposals.best_objective],'ascend');
    proposals = proposals(order);
    best = proposals(1).best_objective;
    lossLimit = best+cfg.relative_basin_loss_tolerance*max(abs(best),eps);
    selected = struct([]);
    for ii = 1:numel(proposals)
        candidate = proposals(ii);
        if candidate.best_objective > lossLimit || numel(selected) >= cap, break; end
        overlaps = false;
        for jj = 1:numel(selected)
            epsilonThreshold = cfg.basin_merge_spacing_factor*max( ...
                candidate.epsilon_spacing,selected(jj).epsilon_spacing);
            lambdaThreshold = cfg.basin_merge_spacing_factor*max( ...
                candidate.lambda_spacing,selected(jj).lambda_spacing);
            overlaps = overlaps || (abs(candidate.center_epsilon- ...
                selected(jj).center_epsilon) <= epsilonThreshold && ...
                abs(candidate.center_lambda-selected(jj).center_lambda) <= ...
                lambdaThreshold);
        end
        if ~overlaps, selected = appendStruct(selected,candidate); end
    end
    if isempty(selected), selected = proposals(1); end
end

function state = updateGlobalIncumbent(state)
    feasible = state.history.feasible & isfinite(state.history.objective);
    index = find(feasible);
    if isempty(index)
        error('PitchingPlungingGrid:NoGlobalIncumbent', ...
            'Search history contains no feasible candidate.');
    end
    [~,location] = min(state.history.objective(index));
    bestIndex = index(location);
    state.best_log10_epsilon = state.history.log10_epsilon(bestIndex);
    state.best_log10_lambda = state.history.log10_lambda(bestIndex);
end

function printActiveBasins(level,basins,history,cfg)
    fprintf('Level %d retained %d basin(s); %d/%d unique evaluations used.\n', ...
        level,numel(basins),uniqueEvaluationCount(history), ...
        cfg.maximum_unique_evaluations);
    for ii = 1:numel(basins)
        fprintf('  basin %d: logeps %.8f, loglambda %.8f, loss %.8e\n', ...
            basins(ii).id,basins(ii).center_epsilon, ...
            basins(ii).center_lambda,basins(ii).best_objective);
    end
end

function count = countNewBasinPoints(basins,gridSize,history)
    pending = zeros(0,2);
    count = 0;
    for ii = 1:numel(basins)
        logEpsilon = refinementAxis(basins(ii).epsilon_bounds, ...
            basins(ii).center_epsilon,gridSize(1));
        logLambda = refinementAxis(basins(ii).lambda_bounds, ...
            basins(ii).center_lambda,gridSize(2));
        [newCount,pending] = countNewGridPoints( ...
            logEpsilon,logLambda,history,pending);
        count = count+newCount;
    end
end

function [count,pending] = countNewGridPoints(logEpsilon,logLambda,history,pending)
    count = 0;
    for ie = 1:numel(logEpsilon)
        for il = 1:numel(logLambda)
            point = [logEpsilon(ie),logLambda(il)];
            inHistory = any(abs(history.log10_epsilon-point(1)) <= 1e-13 & ...
                abs(history.log10_lambda-point(2)) <= 1e-13);
            inPending = ~isempty(pending) && any( ...
                abs(pending(:,1)-point(1)) <= 1e-13 & ...
                abs(pending(:,2)-point(2)) <= 1e-13);
            if ~inHistory && ~inPending
                count = count+1;
                pending(end+1,:) = point; %#ok<AGROW>
            end
        end
    end
end

function count = uniqueEvaluationCount(history)
    count = sum(~history.reused);
end

function values = refinementAxis(bounds,center,nPoints)
    values = linspace(bounds(1),bounds(2),nPoints);
    [~,nearest] = min(abs(values-center));
    values(nearest) = center;
    values = unique(sort(values));
end

function array = appendStruct(array,item)
    if isempty(array)
        array = item;
    else
        array(end+1) = item;
    end
end

function history = evaluateGrid(logEpsilon,logLambda,level,basinId,history, ...
        prep,dataVal,D2full,wfun,predHorizon,cfg)
    nCandidates = numel(logEpsilon)*numel(logLambda);
    candidateCounter = 0;
    for ie = 1:numel(logEpsilon)
        le = logEpsilon(ie);
        epsilon = 10^le;
        needsKernel = false;
        for il = 1:numel(logLambda)
            ll = logLambda(il);
            old = find(abs(history.log10_epsilon-le) <= 1e-13 & ...
                abs(history.log10_lambda-ll) <= 1e-13,1,'first');
            needsKernel = needsKernel || isempty(old);
        end

        kernelOK = true;
        kernelData = struct();
        if needsKernel
            try
                kernelData = prepareTrainingKernel( ...
                    D2full,epsilon,cfg.kernel_family);
            catch
                kernelOK = false;
            end
        end

        for il = 1:numel(logLambda)
            candidateCounter = candidateCounter+1;
            ll = logLambda(il);
            lambda = 10^ll;
            old = find(abs(history.log10_epsilon-le) <= 1e-13 & ...
                abs(history.log10_lambda-ll) <= 1e-13,1,'first');
            if ~isempty(old)
                feasible = history.feasible(old);
                objective = history.objective(old);
                reused = true;
            elseif ~kernelOK
                feasible = false;
                objective = inf;
                reused = false;
            else
                fprintf('  candidate %d/%d: logeps %.8f, loglambda %.8f ... ', ...
                    candidateCounter,nCandidates,le,ll);
                [objective,feasible,status] = evaluatePreparedCandidate( ...
                    kernelData,prep,dataVal,lambda,wfun,predHorizon,cfg);
                reused = false;
                if feasible
                    fprintf('loss %.8e\n',objective);
                else
                    fprintf('infeasible (%s)\n',status);
                end
            end
            history = [history;table(level,basinId,le,ll,feasible,objective,reused, ...
                'VariableNames',history.Properties.VariableNames)]; %#ok<AGROW>
        end
    end
end

function [objective,ok,status] = evaluateCandidate(theta,prep, ...
        dataVal,D2full,wfun,predHorizon,cfg)
    objective = inf;
    ok = false;
    status = "invalid_theta";
    if any(~isfinite(theta))
        return;
    end
    try
        kernelData = prepareTrainingKernel( ...
            D2full,10^theta(1),cfg.kernel_family);
    catch ME
        status = "kernel_failed:"+string(ME.identifier);
        return;
    end
    [objective,ok,status] = evaluatePreparedCandidate(kernelData, ...
        prep,dataVal,10^theta(2),wfun,predHorizon,cfg);
end

function [objective,ok,status] = evaluatePreparedCandidate( ...
        kernelData,prep,dataVal,lambda,wfun,predHorizon,cfg)
    objective = inf;
    ok = false;
    try
        G = kernelData.Kxx+lambda*eye(size(kernelData.Kxx,1));
        G = 0.5*(G+G.');
        if any(~isfinite(G(:)))
            status = "nonfinite_gram";
            return;
        end
        [L,p] = chol(G,'lower');
        if p ~= 0
            status = "chol_failed";
            return;
        end
        beta = L'\(L\prep.Y);
        if any(~isfinite(beta(:)))
            status = "nonfinite_beta";
            return;
        end
        model = struct('data_train_x',prep.X, ...
            'epsilon',kernelData.epsilon, ...
            'kernel_family',kernelData.kernel_family, ...
            'q1_train_x',kernelData.q1_train_x, ...
            'q2_train_x',kernelData.q2_train_x,'beta_x',beta);
        objective = validationRolloutLoss( ...
            model,dataVal,wfun,predHorizon,cfg.absolute_state_limit);
        if ~isfinite(objective)
            status = "nonfinite_rollout";
            return;
        end
        ok = true;
        status = "ok";
    catch ME
        status = "evaluation_failed:"+string(ME.identifier);
    end
end

function kernelData = prepareTrainingKernel(D2trainX,epsilon,kernelFamily)
    if ~(isfinite(epsilon) && epsilon > 0)
        error('PitchingPlungingGrid:InvalidEpsilon','epsilon must be positive.');
    end
    fullData = buildKernelDataFromD2(D2trainX,epsilon,kernelFamily);
    Kxx = fullData.Kfull;
    Kxx = 0.5*(Kxx+Kxx.');
    kernelData = struct('epsilon',epsilon, ...
        'kernel_family',char(string(kernelFamily)), ...
        'q1_train_x',fullData.q1_train_x, ...
        'q2_train_x',fullData.q2_train_x,'Kxx',Kxx);
end

function kernelData = buildKernelDataFromD2(D2trainX,epsilon,kernelFamily)
    K0 = exp(-D2trainX/(4*epsilon));
    switch string(kernelFamily)
        case "dm"
            q1 = sum(K0,2).^(-1);
            if any(~isfinite(q1))
                error('PitchingPlungingGrid:NonfiniteQ1', ...
                    'Training density normalization q1 is nonfinite.');
            end
            K1 = (K0.*q1).*q1.';
            q2 = sum(K1,2).^(-1/2);
            if any(~isfinite(q2))
                error('PitchingPlungingGrid:NonfiniteQ2', ...
                    'Training density normalization q2 is nonfinite.');
            end
            Kfull = (K1.*q2).*q2.';
        case "rbf"
            q1 = zeros(0,1);
            q2 = zeros(0,1);
            Kfull = K0;
        otherwise
            error('PitchingPlungingGrid:KernelFamily', ...
                'Unknown kernel family: %s',kernelFamily);
    end
    Kfull = 0.5*(Kfull+Kfull.');
    kernelData = struct('epsilon',epsilon, ...
        'kernel_family',char(string(kernelFamily)), ...
        'q1_train_x',q1,'q2_train_x',q2,'Kfull',Kfull);
end

function loss = validationRolloutLoss( ...
        model,dataVal,wfun,predHorizon,absoluteStateLimit)
    [T,nVal,r] = size(dataVal);
    H = min(predHorizon,T);

    prediction = zeros(H,nVal,r);
    current = reshape(dataVal(1,:,:),nVal,r);
    prediction(1,:,:) = reshape(current,1,nVal,r);
    for step = 2:H
        current = predictModel(model,current);
        if any(~isfinite(current(:))) || ...
                max(abs(current(:))) > absoluteStateLimit
            loss = inf;
            return;
        end
        prediction(step,:,:) = reshape(current,1,nVal,r);
    end
    target = dataVal(1:H,:,:);
    t = (0:H-1).';
    weights = wfun(t);
    weights = weights(:);
    if numel(weights) ~= H || any(~isfinite(weights)) || ...
            norm(weights) <= 0
        error('PitchingPlungingGrid:ValidationWeights', ...
            ['wfun must return one finite, nonzero weight per ', ...
            'validation snapshot.']);
    end
    weights = weights/norm(weights);
    errorTensor = (prediction-target).*reshape(weights,H,1,1);
    denominator = norm(target(:));
    if ~(isfinite(denominator) && denominator > 0)
        loss = inf;
        return;
    end
    loss = norm(errorTensor(:))/denominator;
end

function prediction = predictModel(model,query)
    if isvector(query), query = reshape(query,1,[]); end
    D2 = specdm_pairwise_sqdist(double(query),model.data_train_x);
    K0 = exp(-D2/(4*model.epsilon));
    if string(model.kernel_family) == "rbf"
        Kquery = K0;
        prediction = Kquery*model.beta_x;
        return;
    end
    denQ1 = sum(K0,2);
    if any(denQ1 <= realmin) || any(~isfinite(denQ1))
        error('PitchingPlungingGrid:QueryQ1','Invalid query q1 normalization.');
    end
    q1Query = 1./denQ1;
    K1 = (K0.*q1Query).*model.q1_train_x.';
    denQ2 = sum(K1,2);
    if any(denQ2 <= realmin) || any(~isfinite(denQ2))
        error('PitchingPlungingGrid:QueryQ2','Invalid query q2 normalization.');
    end
    q2Query = denQ2.^(-1/2);
    Kquery = (K1.*q2Query).*model.q2_train_x.';
    prediction = Kquery*model.beta_x;
end

function bounds = refinedBounds(center,spacing,globalBounds)
    bounds = [max(globalBounds(1),center-spacing), ...
        min(globalBounds(2),center+spacing)];
end

function spacing = gridSpacing(values)
    if numel(values) < 2
        spacing = 0;
    else
        spacing = max(diff(values));
    end
end

function tf = isOnBoundary(value,bounds)
    tf = abs(value-bounds(1)) <= 1e-10 || ...
        abs(value-bounds(2)) <= 1e-10;
end

function history = emptyGridHistory()
    history = table('Size',[0 7], ...
        'VariableTypes',{'double','double','double','double','logical', ...
        'double','logical'}, ...
        'VariableNames',{'level','basin_id','log10_epsilon','log10_lambda', ...
        'feasible','objective','reused'});
end

