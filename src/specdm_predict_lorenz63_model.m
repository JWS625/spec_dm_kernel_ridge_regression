function prediction = specdm_predict_lorenz63_model(model,query)
    K = specdm_kernel_query(model.base,query);
    switch model.propagation
        case "recursive_direct_krr"
            prediction = K*model.beta;
        case "recursive_kostic_observable"
            prediction = (K*model.liftBasis)*model.observableDecoder;
        case "recursive_state"
            prediction = K*model.recursiveCoefficient;
        otherwise
            error('SpecDM:LorenzPropagation', ...
                'Unknown Lorenz propagation policy: %s.',model.propagation);
    end
end
