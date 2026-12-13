function coefficient = specdm_apply_lorenz63_operator(model,coefficient)
    if model.kind=="ridge"
        coefficient = model.L\(model.A*(model.L.'\coefficient));
    else
        coefficient = model.operator*coefficient;
    end
end
