function prediction = specdm_predict_direct_krr(model,query)
    prediction = specdm_kernel_query(model.base,query)*model.beta;
end
