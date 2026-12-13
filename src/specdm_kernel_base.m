function base = specdm_kernel_base(X,epsilon,kernelType,distanceScaleSquared)
    
    kernelType = upper(string(kernelType));
    if ~(isscalar(epsilon) && isfinite(epsilon) && epsilon > 0)
        error('SpecDM:Epsilon','epsilon must be positive and finite.');
    end
    if ~(isscalar(distanceScaleSquared) && isfinite(distanceScaleSquared) && ...
            distanceScaleSquared > 0)
        error('SpecDM:DistanceScale','The squared distance scale must be positive.');
    end
    D2 = specdm_pairwise_sqdist(X,X)/distanceScaleSquared;
    K0 = exp(-D2/(4*epsilon));
    switch kernelType
        case "DM"
            q1 = sum(K0,2).^(-1);
            K1 = (K0.*q1).*q1.';
            q2 = sum(K1,2).^(-1/2);
            G0 = (K1.*q2).*q2.';
        case "RBF"
            q1 = zeros(0,1);
            q2 = zeros(0,1);
            G0 = K0;
        otherwise
            error('SpecDM:KernelType','kernelType must be "DM" or "RBF".');
    end
    G0 = .5*(G0+G0.');
    if any(~isfinite(G0),'all')
        error('SpecDM:KernelMatrix','The training Gram matrix is nonfinite.');
    end
    base = struct('X',double(X),'epsilon',epsilon,'kernelType',kernelType, ...
        'distanceScaleSquared',distanceScaleSquared,'q1',q1,'q2',q2, ...
        'G0',G0);
end
