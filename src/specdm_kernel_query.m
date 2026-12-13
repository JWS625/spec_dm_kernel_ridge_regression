function K = specdm_kernel_query(base,query)
    
    if isvector(query)
        query = reshape(query,1,[]);
    end
    
    D2 = specdm_pairwise_sqdist(query,base.X)/base.distanceScaleSquared;
    K0 = exp(-D2/(4*base.epsilon));
    if base.kernelType == "DM"
        q1Query = sum(K0,2).^(-1);
        K1 = (K0.*q1Query).*base.q1.';
        q2Query = sum(K1,2).^(-1/2);
        K = (K1.*q2Query).*base.q2.';
    else
        K = K0;
    end
    if any(~isfinite(K),'all')
        error('SpecDM:KernelEvaluation','The query kernel matrix is nonfinite.');
    end
end
