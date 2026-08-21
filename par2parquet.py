import json
import numpy as np
import pandas
import pyarrow as pa
import pyarrow.parquet as pq
import re
import jax
import jax.numpy as jnp



def par2parquet(par, header, parquet_path):
    """
    Take a HITRAN .par file and its corresponding header file, and convert it to a Parquet file for efficient storage and retrieval.
    Adapted from the HAPI storage2cache function
    """

    data = open(par,'r')
    header = json.loads(open(header,'r').read())

    quantities = header['order']
    formats = [header['format'][qnt].lower() for qnt in quantities]
    types = {'d':int, 'f':float, 'e':float, 's':str}
    dtypes = [types[fmt[-1]] for fmt in formats]

    converters = []
    end = 0
    for qnt, fmt in zip(quantities, formats):
        # pre-defined positions are needed to skip the existing parameters in headers (new feature)
        if 'position' in header:
            start = header['position'][qnt]
        else:
            start = end
        dtype = types[fmt[-1]]
        aux = fmt[fmt.index('%')+1:-1]
        if '.' in aux:
            aux = aux[:aux.index('.')]
        size = int(aux)
        end = start + size
        def cfunc(line, dtype=dtype, start=start, end=end, qnt=qnt):
            # return dtype(line[start:end]) # this will fail on the float number with D exponent (Fortran notation)
            if dtype in (float,int): # assign NaN if value is hashtagged
                if line[start:end].strip()=='#':
                    return np.nan
            if dtype==float:
                try:
                    return dtype(line[start:end])
                except ValueError: # possible D exponent instead of E 
                    try:
                        return dtype(line[start:end].replace('D','E'))
                    except ValueError: # this is a special case and it should not be in the main version tree!
                        # Dealing with the weird and unparsable intensity format such as "2.700-164, i.e with no E or D characters.
                        res = re.search('(\d\.\d\d\d)\-(\d\d\d)',line[start:end])
                        if res:
                            return dtype(res.group(1)+'E-'+res.group(2))
                        else:
                            raise Exception('PARSE ERROR: unknown format of the par value (%s)'%line[start:end])
            elif dtype==int and qnt=='local_iso_id':
                if line[start:end]=='0': return 10
                try:
                    return dtype(line[start:end])
                except ValueError:
                    # convert letters to numbers: A->11, B->12, etc... ; .par file must be in ASCII or Unicode.
                    return 11+ord(line[start:end])-ord('A')
            else:
                return dtype(line[start:end])
        #cfunc.__doc__ = 'converter {} {}'.format(qnt, fmt) # doesn't work in earlier versions of Python
        converters.append(cfunc)
        #start = end
    #data_matrix = [[cvt(line) for cvt in converters] for line in InfileData]
    flag_EOF = False
    line_count = 0

    schema = pa.schema([(qnt, pa.from_numpy_dtype(dtype)) for qnt,dtype in zip(quantities,dtypes)])
    
    writer = None

    while True:
        #read 10000 lines
        data_matrix = []
        for _ in range(10000):
            line = data.readline()
            if line=='': # end of file is represented by an empty string
                flag_EOF = True
                break
            data_matrix.append([cvt(line) for cvt in converters])
            line_count += 1

        
        table = pa.Table.from_pandas(pandas.DataFrame(data_matrix, columns=quantities))

        if writer is None:
            writer = pq.ParquetWriter(parquet_path, schema=schema, compression = 'zstd', use_dictionary=True)

        writer.write_table(table)
        print("chunk processed, total lines processed: {}".format(line_count))
        if flag_EOF:
            break


def add_metadata(parquet_path, T_values):
    """
    Take a parquet file and compute metadata:
    - unique molecule pairs (molec_id, local_iso_id)
    - max_gamma_species (max of gamma_air and gamma_self across all lines)
    - min_n_air and max_n_air (min and max of n_air across all lines)
    - max_halfwidth and min_halfwidth (max and min of halfwidth across all lines for each temperature in T_values)
    Store the metadata in a JSON file with the name {parquet_path}_metadata.json
    """


    
    parquet = pq.ParquetFile(parquet_path)
    unique_molecule_pairs = set()

    #Store max(gamma_air and gamma_self across all lines) and min/max(n_air across all lines).
    max_gamma_species = float('-inf')
    min_n_air = float('inf')
    max_n_air = float('-inf')

    #for the DCT speed-up, we also care about max_halfwidth and min_halfwidth
    max_halfwidth = jnp.full(len(T_values), float('-inf'))
    min_halfwidth = jnp.full(len(T_values), float('inf'))

    lines_processed = 0
    last_print = 0

    def handle_row(gamma_air, gamma_self, n_air):
        bigger_gamma = jnp.maximum(gamma_air, gamma_self)
        smaller_gamma = jnp.minimum(gamma_air, gamma_self)
        halfwidth_big = bigger_gamma * (296.0 / T_values) ** n_air
        halfwidth_small = smaller_gamma * (296.0 / T_values) ** n_air
        return halfwidth_big, halfwidth_small

    handle_batch = jax.jit(jax.vmap(handle_row))

    for batch in parquet.iter_batches(batch_size=16384, columns = ["molec_id", "local_iso_id", "gamma_air", "gamma_self", "n_air"]): #batch_size is 2^14
        molec_id = batch.column("molec_id")
        local_iso_id = batch.column("local_iso_id")
        gamma_air = batch.column("gamma_air")
        gamma_self = batch.column("gamma_self")
        n_air = batch.column("n_air")

        table = pa.Table.from_arrays([molec_id, local_iso_id], names=["molec_id", "local_iso_id"])
        batch_grouped = table.group_by(["molec_id", "local_iso_id"])
        batch_unique = batch_grouped.aggregate([("molec_id", "count")]).to_pandas()

        M_I_pairs = set(zip(batch_unique["molec_id"], batch_unique["local_iso_id"]))
        unique_molecule_pairs.update(M_I_pairs)

        # Update max_gamma_species
        max_gamma_air = gamma_air.to_numpy().max()
        max_gamma_self = gamma_self.to_numpy().max()
        max_gamma_species = max(max_gamma_species, max_gamma_air, max_gamma_self)

        # For each temperature, compute halfwidth small and large
        halfwidth_big, halfwidth_small = handle_batch(gamma_air.to_numpy(), gamma_self.to_numpy(), n_air.to_numpy()) #n_batch x len(T_values)
        max_halfwidth_big = jnp.max(halfwidth_big, axis=0)
        min_halfwidth_small = jnp.min(halfwidth_small, axis=0)
        max_halfwidth = jnp.maximum(max_halfwidth, max_halfwidth_big)
        min_halfwidth = jnp.minimum(min_halfwidth, min_halfwidth_small)

        # Update n_air bounds
        min_n_air = min(min_n_air, n_air.to_numpy().min())
        max_n_air = max(max_n_air, n_air.to_numpy().max())

        lines_processed += len(molec_id)
        if lines_processed - last_print >= 100000:
            print(f"Processed {lines_processed} lines so far...")
            last_print = lines_processed

    print(f"Total lines processed: {lines_processed}")

    json_metadata = {'molecule_id_pairs': sorted(unique_molecule_pairs), 'max_gamma_species': max_gamma_species, 'min_n_air': min_n_air, 'max_n_air': max_n_air, 'T_values': T_values.tolist(), 'max_halfwidth': max_halfwidth.tolist(), 'min_halfwidth': min_halfwidth.tolist()}
    json_path = parquet_path.replace(".parquet", "_metadata.json")
    with open(json_path, "w") as f:
        json.dump(json_metadata, f)
