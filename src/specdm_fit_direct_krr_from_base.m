function model = specdm_fit_direct_krr_from_base(base,Y,lambda)
    
    G = base.G0+lambda*eye(size(base.X,1));
    G = .5*(G+G.');
    [L,p] = chol(G,'lower');
    if p ~= 0
        error('SpecDM:Cholesky','G_lambda failed Cholesky at pivot %d.',p);
    end
    beta = L.'\(L\Y);
    model = struct('base',base,'L',L,'beta',beta);
end
