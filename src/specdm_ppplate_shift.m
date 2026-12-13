function DYX = specdm_ppplate_shift(pairLengths)
    n = sum(pairLengths);
    rows = zeros(n-numel(pairLengths),1);
    offset = 0;
    rowOffset = 0;
    for index = 1:numel(pairLengths)
        count = pairLengths(index);
        selected = rowOffset+(1:count-1);
        rows(selected) = offset+(1:count-1).';
        offset = offset+count;
        rowOffset = rowOffset+count-1;
    end
    DYX = sparse(rows,rows+1,1,n,n);
end
