from sys import argv

from dctr_hitran import dctr_absorptionCoefficient_lorentz, wavenumber_grid
import numpy as np
from time import time
import zarr


job_number, parquetname = int(argv[1]) - 1, argv[2]
#job_number is used to index T_array
print("Job number: ", job_number, "parquetname: ", parquetname)

res = 0.0135
wn_min = 400
two_exponent = np.log2((28571 - wn_min) / res)
wn_max = wn_min + (2**two_exponent - 1)*res
Ts = np.linspace(273, 1600, 80)
molefractions = np.linspace(0.01, 1.0, 20)
parquetnames = ["CH4_HITEMP2020", "CO_HITEMP2019", "CO2_HITEMP2024", "H2O_combined", "NO_HITEMP2019", "NO2_HITEMP2019"]

p_i = np.where(np.array(parquetnames) == parquetname)[0][0]



n_Ts_per_job = 20
T_chunk_begin = job_number * n_Ts_per_job
T_chunk_end = (job_number + 1) * n_Ts_per_job

Ts = Ts[T_chunk_begin:T_chunk_end]

z = zarr.open("../SpectralData/Spectra/LUT.zarr/absorption_coefficients", mode = "a")
computed = zarr.open("../SpectralData/Spectra/LUT.zarr/has_been_computed", mode = "a")

bs = 32768 * 4
print("Batch size: ", bs, " resolution: ", res, " wn_min: ", wn_min, " wn_max: ", wn_max, "Ts: ", Ts, "molefractions: ", molefractions, "p_i: ", p_i)
t = time()

MIN_VAL = np.array([2**(-149)], dtype=np.float32)
MAX_VAL = np.array([1.4 * 10**(-15)], dtype=np.float32)

def float32touint16(arr):
    #logarithmic scaling to map the range [min_val, max_val] to [1, 65535]
    zero = arr < MIN_VAL
    maximal = arr >= MAX_VAL

    valid = ~zero & ~maximal

    encoded = np.zeros_like(arr, dtype=np.uint16)
    x = (np.log(arr[valid]) - np.log(MIN_VAL)) / (np.log(MAX_VAL) - np.log(MIN_VAL)) #for nonzero values, maps between 0 and 1
    x = np.clip(x, 0, 1) * (2**16 - 2) #maps between 0 and 2^16 - 2
    x = (1 + np.rint(x)).astype(np.uint16) #maps between 1 and 2^16 - 1

    encoded[valid] = x
    encoded[maximal] = 2**16 - 1

    return encoded



for T_i, T in enumerate(Ts, start = T_chunk_begin):
    for m_i, molefraction in enumerate(molefractions):
        print(f"Computing spectrum for T: {T}, molefraction: {molefraction}")
        _, spectrum = dctr_absorptionCoefficient_lorentz("../SpectralData/HitempParquets/" + parquetname + ".parquet", 
                                                        "../SpectralData/HitempParquets/" + parquetname + "_metadata.json",
                                                        T,
                                                        p_total = 1.0,
                                                        abundances = molefraction,
                                                        wavenumber_begin = wn_min,
                                                        wavenumber_end = wn_max,
                                                        wavenumber_step = res,
                                                        batch_size = bs)


        spectrum_uint = float32touint16(spectrum)
        z[:, T_i, p_i, m_i] = spectrum_uint
        computed[T_i, p_i, m_i] = True

        print(f"For T : {T}, molefraction: {molefraction}, took: {time() - t} seconds. Total in spectrum = {np.sum(spectrum)}, total in uint16 spectrum = {np.sum(spectrum_uint)}")

