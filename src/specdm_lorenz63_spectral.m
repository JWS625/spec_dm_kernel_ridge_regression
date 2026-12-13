function result = specdm_lorenz63_spectral(trainingRaw,kernelType,selected,spectrum,reference)

    kernelType = upper(string(kernelType));
    trainingRaw = double(trainingRaw);
    numberOfTrainingPoints = size(trainingRaw,1)-1;

    if ~all(isfield(spectrum,{'theta','order','smoothing'}))
        error('SpecDM:LorenzSpectralSettings', ...
            'The spectral settings are incomplete.');
    end
    if ~all(isfield(reference,{'density','stateMean'}))
        error('SpecDM:LorenzSpectralReference', ...
            'The spectral reference is incomplete.');
    end

    [Kmetric,Xraw] = specdm_lorenz63_koopman_operator( ...
        trainingRaw,kernelType,selected);
    residual = Kmetric'*Kmetric;
    diagonal = 1:numberOfTrainingPoints+1:numberOfTrainingPoints^2;
    residual(diagonal) = residual(diagonal)-1;
    isometryDefect = norm(residual,'fro')/sqrt(numberOfTrainingPoints);
    clear residual;
    [Q,T] = schur(Kmetric,'complex');
    eigenvalues = diag(T);
    coefficients = Q'*(Xraw-reference.stateMean);
    clear Q T Kmetric Xraw;

    theta = reshape(double(spectrum.theta),1,[]);
    [density,normalization] = diagonalSpectralDensity(eigenvalues, ...
        coefficients,theta,spectrum.order,spectrum.smoothing,2000);
    [fullL2Error,positiveL2Error] = spectralErrors(theta,density, ...
        reference.density);
    result = struct( ...
        'implementation',"direct_cholesky_metric_schur_v1", ...
        'trainingPoints',numberOfTrainingPoints, ...
        'kernel',kernelType, ...
        'epsilon',selected.epsilon, ...
        'lambda',selected.lambda, ...
        'spectralOrder',spectrum.order, ...
        'spectralSmoothing',spectrum.smoothing, ...
        'theta',theta, ...
        'density',density, ...
        'eigenvalues',eigenvalues, ...
        'fullL2Error',fullL2Error, ...
        'positiveL2Error',positiveL2Error, ...
        'positiveL2ErrorRms',sqrt(mean(positiveL2Error.^2)), ...
        'isometryDefect',isometryDefect, ...
        'normalization',normalization);
end

function [density,info] = diagonalSpectralDensity( ...
        eigenvalues,C,theta,order,smoothing,blockSize)
    [poles,residues] = rationalKernel(order);
    weights = abs(C).^2;
    density = zeros(size(C,2),numel(theta));
    for poleID = 1:numel(poles)
        for first = 1:blockSize:numel(theta)
            index = first:min(first+blockSize-1,numel(theta));
            z = exp(1i*theta(index)-1i*smoothing*poles(poleID));
            cayley = 1+2*z./(eigenvalues(:)-z);
            density(:,index) = density(:,index)- ...
                real(residues(poleID)*(weights.'*cayley))/(2*pi);
        end
    end
    dtheta = theta(2)-theta(1);
    rawMass = sum(density,2)*dtheta;
    absoluteMass = sum(abs(density),2)*dtheta;
    cancellationRatio = abs(rawMass)./max(absoluteMass,eps);
    valid = isfinite(rawMass) & isfinite(absoluteMass) & absoluteMass > eps & ...
        cancellationRatio >= 1e-8;
    for component = 1:size(density,1)
        if valid(component)
            density(component,:) = real(density(component,:)/rawMass(component));
        else
            density(component,:) = NaN;
        end
    end
    info = struct('rawMass',rawMass,'absoluteMass',absoluteMass, ...
        'cancellationRatio',cancellationRatio,'valid',valid);
end

function [fullL2,positiveL2] = spectralErrors(theta,density,reference)
    reference = double(reference);
    if size(reference,2) ~= numel(theta) && size(reference,1) == numel(theta)
        reference = reference.';
    end
    if ~isequal(size(reference),size(density))
        error('SpecDM:LorenzSpectralReferenceSize', ...
            'The reference density dimensions do not match the estimate.');
    end
    positive = theta >= 0;
    difference = density-reference;
    fullL2 = sqrt(trapz(theta,abs(difference).^2,2));
    positiveL2 = sqrt(trapz(theta(positive), ...
        abs(difference(:,positive)).^2,2));
end

function [poles,residues] = rationalKernel(order)
    poles = 1i+(2*(1:order)/(order+1)-1);
    if order == 6
        residues = [(725+1015i)/192;(-2775-6475i)/192; ...
            (1073+7511i)/96;(1073-7511i)/96; ...
            (-2775+6475i)/192;(725-1015i)/192];
    else
        V = zeros(order);
        for column = 1:order
            V(:,column) = poles.^(column-1);
        end
        residues = transpose(V)\eye(order,1);
    end
end
