function result = specdm_ppplate_spectral( ...
    kernelType,selected,dataDirectory,numberOfModesToDisplay)
    numberOfFrequencyComponents = 19;
    numberOfBranches = 12;
    if ~(isscalar(numberOfModesToDisplay) && ...
            numberOfModesToDisplay==fix(numberOfModesToDisplay) && ...
            numberOfModesToDisplay>=1 && ...
            numberOfModesToDisplay<=numberOfBranches)
        error('SpecDM:PlateDisplayedModes', ...
            'numberOfModesToDisplay must be an integer from 1 to %d.', ...
            numberOfBranches);
    end
    data = specdm_ppplate_data(12*199,dataDirectory,"spectral",1);
    prep = data.prep;
    base = specdm_kernel_base(prep.X,selected.epsilon,kernelType,1);
    n = size(prep.X,1);
    G = base.G0+selected.lambda*eye(n);
    G = .5*(G+G.');
    A = specdm_kernel_query(base,prep.Y)+ ...
        selected.lambda*specdm_ppplate_shift(prep.pairLengths);
    [L,p] = chol(G,'lower');
    if p ~= 0
        error('SpecDM:PlateSpectralCholesky','G_lambda failed at pivot %d.',p);
    end

    [V,Dmu] = eig(G,A,'qz');
    mu = diag(Dmu);
    zeta = 1./mu;
    V = V./sqrt(sum(abs(V).^2,1));
    eigenfunctionSamples = G*V;
    decoder = L.'\(L\prep.X);
    koopmanModes = V\decoder;
    metricOperator = (A/L.')/L;
    [Q,T] = schur(metricOperator,'complex');
    theta = linspace(2*pi*.1*.05,2*pi*.1*5.1,6000).';
    coordinateWeight = mean(abs(Q'*prep.X).^2,2);
    density = spectralMeasure(diag(T),coordinateWeight,theta,6,.05,128);
    frequency = theta/(2*pi*.1);
    density(~isfinite(density) | density<=0) = realmin;
    area = trapz(frequency,density);
    if ~(isfinite(area) && area>eps)
        error('SpecDM:PlateSpectralMeasure', ...
            'The smoothed spectral measure has nonpositive mass.');
    end
    density = density/area;     % this is only for scaling the density to make unit area

    [candidatePeakFrequency,candidatePeakIndex] = sequentialSpectralPeaks( ...
        frequency,density,.5/(200*.1));
    [groups,selectedPeakPosition] = frequencyGroups( ...
        zeta,koopmanModes,eigenfunctionSamples,n,.1,1e-3, ...
        candidatePeakFrequency,.5/(200*.1),1e-12, ...
        numberOfFrequencyComponents,numberOfBranches);
    peakFrequency = candidatePeakFrequency(selectedPeakPosition);
    spectralPeakIndex = candidatePeakIndex(selectedPeakPosition);
    fprintf('Detected first spectral peak: %.6f Hz.\n',peakFrequency(1));
    fprintf(['Selected %d sequential peaks and %d near-unit-circle ', ...
        'eigenvalues per peak.\n'],numberOfFrequencyComponents,numberOfBranches);
    fprintf('Skipped %d unsupported local maxima before the final selected peak.\n', ...
        selectedPeakPosition(end)-numberOfFrequencyComponents);
    branchWeight = zeros(numberOfFrequencyComponents,numberOfBranches);
    for component = 1:numberOfFrequencyComponents
        branchWeight(component,:) = ...
            groups.singularValues{component}(1:numberOfBranches).';
    end
    modeShapeComponent = 1;
    referenceDensity = interp1(frequency,density, ...
        groups.peakFrequency(1),'linear');
    referenceWeight = sum(branchWeight(1,:));
    if ~(isfinite(referenceDensity) && referenceDensity>0 && ...
            isfinite(referenceWeight) && referenceWeight>0)
        error('SpecDM:PlateModalSpectrum', ...
            'The discrete spectrum cannot be scaled to the spectral measure.');
    end
    modalScale = referenceDensity/referenceWeight;
    modalSpectrum = modalScale*branchWeight;

    ny = 299;
    nx = 599;
    if size(prep.Vr,1) ~= nx*ny
        error('SpecDM:PlateFieldDimensions', ...
            'Expected %d physical-vorticity coordinates; found %d.', ...
            nx*ny,size(prep.Vr,1));
    end
    reducedModes = groups.spatialModes{modeShapeComponent}( ...
        :,1:numberOfModesToDisplay);
    liftScale = prep.sr./prep.srNorm;
    modeShapes = complex(zeros(ny,nx,numberOfModesToDisplay));
    for modeID = 1:numberOfModesToDisplay
        physicalMode = prep.Vr*(liftScale.*reducedModes(:,modeID));
        physicalMode = canonicalPhase(physicalMode);
        modeShapes(:,:,modeID) = flipud(reshape(physicalMode,ny,nx));
    end
    groupedEigenvalueIndices = unique(vertcat(groups.memberIndices{:}));
    result = struct('eigenvalues',zeta,'frequency',frequency, ...
        'spectralMeasure',density,'frequencyGroups',groups, ...
        'modalSpectrum',modalSpectrum, ...
        'groupedEigenvalueIndices',groupedEigenvalueIndices, ...
        'numberOfFrequencyComponents',numberOfFrequencyComponents, ...
        'numberOfBranches',numberOfBranches, ...
        'firstPeakFrequency',peakFrequency(1), ...
        'peakFrequency',peakFrequency, ...
        'spectralPeakIndex',spectralPeakIndex, ...
        'candidatePeakFrequency',candidatePeakFrequency, ...
        'selectedPeakPosition',selectedPeakPosition, ...
        'numberOfModesToDisplay',numberOfModesToDisplay, ...
        'modeShapeComponent',modeShapeComponent, ...
        'modeShapeFrequency', ...
        groups.representativeFrequency(modeShapeComponent), ...
        'modeShapes',modeShapes,'fieldSize',[ny nx], ...
        'podOrder',prep.r, ...
        'allocationCase',1,'trainingPhases',data.trainPhases);
end

function density = spectralMeasure(values,weights,theta,order,smear,blockSize)
    [poles,residues] = rationalKernel(order);
    density = zeros(size(theta));
    for first = 1:blockSize:numel(theta)
        index = first:min(first+blockSize-1,numel(theta));
        block = zeros(1,numel(index));
        for pole = 1:order
            z = exp(1i*theta(index).'-1i*smear*poles(pole));
            rho = (values(:)+z)./(values(:)-z);
            block = block-real(residues(pole)*(weights(:).'*rho))/(2*pi);
        end
        density(index) = block;
    end
end

function [poles,residues] = rationalKernel(order)
    poles = 1i+(2*(1:order)/(order+1)-1);
    if order ~= 6, error('SpecDM:RationalOrder','Only order six is used here.'); end
    residues = [(725+1015i)/192;(-2775-6475i)/192; ...
        (1073+7511i)/96;(1073-7511i)/96; ...
        (-2775+6475i)/192;(725-1015i)/192];
end

function [peakFrequency,peakIndex] = sequentialSpectralPeaks( ...
    frequency,density,minimumPeakSeparation)
    localMaximum = false(size(density));
    localMaximum(2:end-1) = density(2:end-1)>density(1:end-2) & ...
        density(2:end-1)>=density(3:end);
    peakThreshold = max(2*median(density),1e-3*max(density));
    candidate = find(localMaximum & density>=peakThreshold);
    if isempty(candidate)
        error('SpecDM:PlateFirstPeak', ...
            'No local maximum was detected in the smoothed spectral measure.');
    end
    allPeakIndex = find(localMaximum);
    firstPeakIndex = candidate(1);
    allPeakIndex = allPeakIndex(allPeakIndex>=firstPeakIndex);
    peakIndex = firstPeakIndex;
    for candidateIndex = allPeakIndex(:).'
        if frequency(candidateIndex) <= ...
                frequency(peakIndex(end))+minimumPeakSeparation
            continue;
        end
        peakIndex(end+1,1) = candidateIndex; %#ok<AGROW>
    end
    peakFrequency = frequency(peakIndex);
end

function [groups,selectedPeakPosition] = frequencyGroups( ...
    zeta,modes,psi,n,dt,radialTol,peakFrequency,frequencyTolerance, ...
    imagTol,numberOfComponents,numberOfBranches)
    fs = 1/dt;
    frequency = mod(angle(zeta)/(2*pi*dt),fs);
    fold = frequency > fs/2;
    frequency(fold) = fs-frequency(fold);
    candidate = abs(abs(zeta)-1) <= radialTol & imag(zeta) > imagTol & frequency > 0;
    if ~any(candidate)
        error('SpecDM:PlateFrequencyGroups', ...
            'No upper-half-plane near-unit-circle eigenvalues were detected.');
    end
    members = cell(numberOfComponents,1);
    selectedPeakPosition = zeros(numberOfComponents,1);
    available = candidate;
    component = 0;
    for peakPosition = 1:numel(peakFrequency)
        frequencyError = abs(frequency-peakFrequency(peakPosition));
        possible = find(available & frequencyError<=frequencyTolerance);
        if numel(possible) < numberOfBranches
            continue;
        end
        component = component+1;
        ranking = [frequencyError(possible),abs(abs(zeta(possible))-1)];
        [~,order] = sortrows(ranking,[1 2]);
        members{component} = possible(order(1:numberOfBranches));
        available(members{component}) = false;
        selectedPeakPosition(component) = peakPosition;
        if component == numberOfComponents, break; end
    end
    if component < numberOfComponents
        error('SpecDM:PlateFrequencyGroups', ...
            ['Only %d sequential spectral peaks support %d ', ...
            'near-unit-circle eigenvalues within %.6f Hz; %d ', ...
            'supported peaks are required.'],component,numberOfBranches, ...
            frequencyTolerance,numberOfComponents);
    end
    selectedPeakFrequency = peakFrequency(selectedPeakPosition);
    groups = struct('memberIndices',{members}, ...
        'peakFrequency',selectedPeakFrequency(:), ...
        'meanEigenvalue',complex(nan(numberOfComponents,1)), ...
        'representativeFrequency',nan(numberOfComponents,1), ...
        'singularValues',{cell(numberOfComponents,1)}, ...
        'spatialModes',{cell(numberOfComponents,1)}, ...
        'componentCount',numberOfComponents, ...
        'branchesPerComponent',numberOfBranches, ...
        'frequencyTolerance',frequencyTolerance);
    for group = 1:numberOfComponents
        member = members{group};
        groups.memberIndices{group} = member;
        Phi = psi(:,member);
        Gamma = modes(member,:).';
        empiricalGram = (Phi'*Phi)/n;
        empiricalGram = .5*(empiricalGram+empiricalGram');
        covariance = Gamma*empiricalGram*Gamma';
        covariance = .5*(covariance+covariance');
        [U,S,~] = svd(covariance,'econ');
        groups.meanEigenvalue(group) = mean(zeta(member));
        groups.representativeFrequency(group) = ...
            angle(groups.meanEigenvalue(group))/(2*pi*dt);
        groups.singularValues{group} = max(real(diag(S)),0);
        groups.spatialModes{group} = U;
    end
end

function value = canonicalPhase(value)
    [~,index] = max(abs(value));
    value = value*exp(-1i*angle(value(index)));
end
