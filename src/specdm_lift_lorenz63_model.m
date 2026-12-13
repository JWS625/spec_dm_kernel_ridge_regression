function lifted = specdm_lift_lorenz63_model(model,query)
    
    K = specdm_kernel_query(model.base,query);
    if model.kind=="ridge"
        lifted = K/model.L.';
    else
        lifted = K*model.liftBasis;
    end
end
