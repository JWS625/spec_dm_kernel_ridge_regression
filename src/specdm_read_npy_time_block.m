function Xflat = specdm_read_npy_time_block(filename,firstSnapshot,nSnapshots)
    [shape,dataType,fortranOrder,littleEndian,totalHeaderLength] = ...
        readNPYheader(filename);
    if fortranOrder || numel(shape) < 2
        error('SpecDM:NPYLayout','Expected a C-order NPY time-by-field array.');
    end
    if firstSnapshot < 1 || firstSnapshot+nSnapshots-1 > shape(1)
        error('SpecDM:NPYRange','The requested time block is outside %s.',filename);
    end
    switch dataType
        case {'uint8','int8','logical'}, bytesPerElement = 1;
        case {'uint16','int16'}, bytesPerElement = 2;
        case {'uint32','int32','single'}, bytesPerElement = 4;
        case {'uint64','int64','double'}, bytesPerElement = 8;
        otherwise, error('SpecDM:NPYType','Unsupported NPY type %s.',dataType);
    end
    featuresPerSnapshot = prod(double(shape(2:end)));
    byteOffset = double(totalHeaderLength)+double(firstSnapshot-1)* ...
        featuresPerSnapshot*bytesPerElement;
    if littleEndian, machineFormat = 'ieee-le'; else, machineFormat = 'ieee-be'; end
    fid = fopen(filename,'r',machineFormat);
    if fid < 0, error('SpecDM:NPYOpen','Could not open %s.',filename); end
    cleanup = onCleanup(@()fclose(fid));
    if fseek(fid,byteOffset,'bof') ~= 0
        error('SpecDM:NPYSeek','Could not seek in %s.',filename);
    end
    [values,count] = fread(fid,[featuresPerSnapshot,nSnapshots], ...
        [dataType '=>' dataType]);
    if count ~= featuresPerSnapshot*nSnapshots
        error('SpecDM:NPYRead','Incomplete read from %s.',filename);
    end
    reversedShape = [double(shape(end:-1:2)),double(nSnapshots)];
    Xblock = reshape(values,reversedShape);
    Xblock = permute(Xblock,numel(shape):-1:1);
    Xflat = double(reshape(Xblock,nSnapshots,[]));
end
