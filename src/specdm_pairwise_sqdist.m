function D2 = specdm_pairwise_sqdist(A,B)
    A = double(A);
    B = double(B);
    D2 = max(sum(A.^2,2)+sum(B.^2,2).'-2*(A*B.'),0);
end
