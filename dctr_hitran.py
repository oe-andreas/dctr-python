# implement Sudarshan's halfwidth-binned DCT speed-up
# the binning is in log space between min and max halfwidth, which was stored in metadata for each temperature

import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.fft import dct, idct
import json
from hapi_for_jax import PYTIPS_jax, EnvironmentDependency_Intensity_jax
from hapi import environDependenceFn_LinearLaw, environDependenceFn_PowerLaw, abundance
import pyarrow as pa
import pyarrow.parquet as pq


TREF = 296.0
PREF = 1.0

def search_sorted_nearest_jax(array, values):
    """Like np.searchsorted, but returns the index of the nearest value, not just the next larger one. 
    
    array: Array in which to search for indexes (must be 1D and sorted in ascending order)
    values: Values for which to find the nearest indexes in array (can be any shape)

    returns: indexes of the nearest values in array for each value in values (same shape as values)
    """

    idx = jnp.searchsorted(array, values, side="left")

    #searchsorted returns the index of the first element that is larger than the value.

    #sometimes I want to push idx down by one:
    #a) If value is larger than largest element, searchsorted returns len(array); I want to return len(array)-1, the index of the largest element
    idx = jnp.minimum(idx, len(array)-1)

    #b) If value is closer to the element at idx-1 than to the element at idx, I want to push idx down by one
    smaller_is_closer = jnp.abs(values - array[idx-1]) < jnp.abs(values - array[idx])
    #this code is slightly problematic at idx = 0, but then array[-1] = array[n-1] is the largest element, which is always further away than array[0]
    
    idx = jnp.where(smaller_is_closer, idx-1, idx)

    return idx



t_handle_rows, t_accumulate = 0.0, 0.0
lines_handled = 0

def make_batch_handler(T, p_total, molec_id, abundance_factors, air_fraction, hwgrid, wngrid):

    ##extract PYTIPS_JAX(molec_id, ., T) since molec_id and T are constant. Could be marginally faster
    n_isotopes = len(abundance_factors) - 1 #local_iso_id starts at 1, not 0
    SigmaT_list = jnp.array([jnp.nan] + [PYTIPS_jax(molec_id, local_iso_id, T) for local_iso_id in range(1, n_isotopes + 1)]) #local_iso_id starts at 1, not 0
    SigmaT_ref_list = jnp.array([jnp.nan] + [PYTIPS_jax(molec_id, local_iso_id, TREF) for local_iso_id in range(1, n_isotopes + 1)]) #local_iso_id starts at 1, not 0

    def handle_row(
        sw,
        elower,
        nu,
        gamma_air,
        gamma_self,
        delta_air,
        n_air,
        local_iso_id
    ):

        SigmaT = SigmaT_list[local_iso_id]
        SigmaT_ref = SigmaT_ref_list[local_iso_id]

        delta_by_diluent = delta_air * air_fraction + 0 * (1.0 - air_fraction) #tracing the hapi code, this is how delta0 is computed because delta_self is not available and is replaced by default 0.
        deltap_by_diluent = 0 * air_fraction + 0 * (1.0 - air_fraction) #tracing the hapi code, this is how deltap is computed because neither deltap_air nor deltap_self is available so both are replaced by default 0

        delta0 = environDependenceFn_LinearLaw(delta_by_diluent, deltap_by_diluent, T, TREF, p_total, PREF)

        line_center = nu + delta0

        Sw = abundance_factors[local_iso_id] * EnvironmentDependency_Intensity_jax(sw, T, TREF, SigmaT, SigmaT_ref, elower, nu)


        gamma_by_diluent = gamma_air * air_fraction + gamma_self * (1.0 - air_fraction) #since we don't have access to gamma_{other_foreign_species}, we assume that the foreign broadening is dominated by air.

        n_air_by_diluent = n_air #in the case of n_air, hapi does not default to n_self = 0, but to n_self = n_air

        gamma = environDependenceFn_PowerLaw(
            gamma_by_diluent,
            n_air_by_diluent,
            T,
            TREF,
            p = p_total,
            p_ref = PREF
        )

        i_bin = hwgrid.hw_to_bin_index(gamma)
        
        i_wn0 = wngrid.wn_to_index(line_center) #use the shifted line index
        wn0 = wngrid.wavenumber_begin_ext + i_wn0 * wngrid.wavenumber_step #the wavenumber of the left bin

        # compute k
        k = (line_center - wn0) / wngrid.wavenumber_step #fraction of strength to put in the right bin, wn1

        #add (1-k)-fraction of strength to left bin and k-fraction to right bin (this is the approximation to w_0,opt described in the paper)
        valid0 = (i_wn0 >= 0) & (i_wn0 < wngrid.wavenumber_count_ext)
        valid1 = (i_wn0 + 1 >= 0) & (i_wn0 + 1 < wngrid.wavenumber_count_ext)
        i_wn0 = jnp.where(valid0, i_wn0, 0)
        i_wn1 = jnp.where(valid1, i_wn0 + 1, 0)

        #note: if only one is valid, we just ignore the remainder
        Sw_valid0 = jnp.where(valid0, Sw, 0.0)
        Sw_valid1 = jnp.where(valid1, Sw, 0.0)
        
        # to avoid creating the (wavenumber_count, n_bins) array in every row, and adding it to a total outside JIT (which would take 2 arrays + 1 result array), we just return the indices and values, and let the outer function handle the accumulation in-place
        return (i_wn0, i_wn1, i_bin, Sw_valid0 * (1 - k), Sw_valid1 * k)


    handle_rows = jax.vmap(handle_row)

    @jax.jit(donate_argnames = ("spectrum_bin_space"))
    def handle_batch(spectrum_bin_space, #pass in the total spectrum_bin_space to accumulate into, to avoid creating a new array every batch iter
                    sw, elower, nu, gamma_air, gamma_self, delta_air, n_air, local_iso_id):


        
        i_wn0, i_wn1, i_bin, Sw0, Sw1 = handle_rows(sw, elower, nu, gamma_air, gamma_self, delta_air, n_air, local_iso_id)

        #accumulate into spectrum_bin_space
        spectrum_bin_space = spectrum_bin_space.at[i_wn0, i_bin].add(Sw0)
        spectrum_bin_space = spectrum_bin_space.at[i_wn1, i_bin].add(Sw1)

        #t = time.time()
        #t_accumulate += t - t_

        #lines_handled += len(Sw0)

        #print(f"handle_rows: {t_handle_rows/lines_handled:.3g}s/line, accumulate: {t_accumulate/lines_handled:.3g}s/line")

        return spectrum_bin_space

    spectrum_bin_space_total = jnp.zeros((wngrid.wavenumber_count_ext, hwgrid.n_bins))

    return handle_batch, spectrum_bin_space_total


dctr_norm = None #'ortho'
def pad_and_multiply_in_freq_domain(spectrum_bin_space, lorentz_half):
    wavenumber_count, n_bins = spectrum_bin_space.shape
    n_pad = wavenumber_count // 2

    #compute the DCT of the spectrum
    spectrum_bin_space_padded = jnp.pad(spectrum_bin_space, ((n_pad, wavenumber_count - n_pad), (0, 0)), mode='constant') #pad in wavenumber dimension

    lorentz_padded = jnp.pad(lorentz_half, ((0, wavenumber_count), (0,0)), mode='constant') #pad in wavenumber dimension to match spectrum

    
    spectrum_idct = idct(spectrum_bin_space_padded, type=2, axis=0, norm=dctr_norm) * 2 # some trial-and-error showed that idct * 2 corresponds to C#'s IDCT

    lorentz_idct = idct(lorentz_padded, type=2, axis=0, norm=dctr_norm) * 2

    convolution_idct = spectrum_idct * lorentz_idct * (wavenumber_count * 2) #the original code multiplies by NArray2

    return n_pad, wavenumber_count, convolution_idct
    

def dctr_raw_with_summing(spectrum_bin_space, lorentz_half):
    n_pad, wavenumber_count, convolution_idct = pad_and_multiply_in_freq_domain(spectrum_bin_space, lorentz_half)

    #since dct is linear, we can sum over the bins in idct space, and then take the dct of the sum, instead of taking the dct of each bin and summing afterwards. This saves memory and time.
    convolution_idct_summed = jnp.sum(convolution_idct, axis=1)

    convolution = dct(convolution_idct_summed, type=2, axis=0, norm=dctr_norm) / 2 #trial-and-error shows dct/2 corresponds to C#'s DCT

    return convolution[n_pad:n_pad + wavenumber_count] #return only the relevant part of the spectrum, which is the same length as the input spectrum_bin_space


class wavenumber_grid:
    def __init__(self, wavenumber_begin, wavenumber_end, wavenumber_step):
        self.wavenumber_begin = wavenumber_begin
        self.wavenumber_end = wavenumber_end
        self.wavenumber_step = wavenumber_step

        self.wavenumber_count = int(jnp.ceil((wavenumber_end - wavenumber_begin) / wavenumber_step))
        self.wavenumber_grid = wavenumber_begin + jnp.arange(self.wavenumber_count) * wavenumber_step

        #figure out best power-of-two wavenumber_count to use for the DCT
        self.wavenumber_count_ext = 1 << (self.wavenumber_count).bit_length() #next power of two
        self.offset = int((self.wavenumber_count_ext - self.wavenumber_count) // 2) #how many extra points to add on the left side of the grid
        self.wavenumber_begin_ext = wavenumber_begin - self.offset * wavenumber_step
        self.wavenumber_grid_ext = (self.wavenumber_begin_ext + jnp.arange(self.wavenumber_count_ext) * wavenumber_step)        

        # ignore all lines whose line center (before shift) is outside [wavenumber_begin, wavenumber_end] -- this matches C#
        # alternatively, could include lines whose line center is within [wavenumber_begin - c*max_halfwidth, wavenumber_end + c*max_halfwidth]. 
        # Some of those lines would be outside [wavenumber_begin_ext, wavenumber_end_ext] (since the extension just goes to power of 2, it could be that it doesn't even alter the range), and would be ignored
        # The most complete solution would be to perform two levels of extension: First, extend to [wavenumber_begin - c*max_halfwidth, wavenumber_end + c*max_halfwidth], then extend to power of 2.
        self.min_wn_to_consider = wavenumber_begin
        self.max_wn_to_consider = wavenumber_end


    def wn_to_index(self, wn):
        ## in wavenumber space, binning is linear: wn_i = wavenumber_begin + i * wavenumber_step
        ## wavenumber to the left of wn: wavenumber_begin + i * wavenumber_step <= wn
        ## solve for i: i <= (wn - wavenumber_begin) / wavenumber_step
        
        return ((wn - self.wavenumber_begin_ext) / self.wavenumber_step).astype(int) # astype int floors

    def extract_non_extended(self, spectrum):
        return spectrum[self.offset:self.offset + self.wavenumber_count]

class halfwidth_grid:
    def __init__(self, min_halfwidth, max_halfwidth, n_bins):
        self.min_halfwidth = min_halfwidth
        self.max_halfwidth = max_halfwidth
        self.n_bins = n_bins

        self.halfwidth_bin_edges = jnp.logspace(jnp.log10(min_halfwidth), jnp.log10(max_halfwidth), n_bins + 1)
        self.halfwidths = jnp.sqrt(self.halfwidth_bin_edges[:-1] * self.halfwidth_bin_edges[1:]) #geometric mean of edges; this is the natural center for a log-spaced binning

        self.log_halfwidth_ratio = jnp.log(max_halfwidth / min_halfwidth)

    def hw_to_bin_index(self, hw):
        #bin edges are gamma_min * (gamma_max / gamma_min) ** (i / n_bins) for i = 0, 1, ..., n_bins
        #we solve edges[i] <= gamma < edges[i+1] for i
        # gamma_min * (gamma_max / gamma_min) ** (i / n_bins) <= gamma
        # i <= n_bins * log(gamma / gamma_min) / log(gamma_max / gamma_min)
        i_bin = jnp.floor(self.n_bins * (jnp.log(hw / self.min_halfwidth)) / self.log_halfwidth_ratio).astype(int)
        i_bin = jnp.clip(i_bin, 0, self.n_bins - 1) #clip to valid range -- only the max_halfwidth would be mapped to n_bins; we push it infinitesimmaly down, so that it is included in the last bin        
        return i_bin



def dctr_absorptionCoefficient_lorentz(
        parquet_path,
        metadata_path,
        T,
        p_total,
        abundances,
        wavenumber_begin,
        wavenumber_end,
        wavenumber_step,
        n_width_bins = 128,
        batch_size = 16384 * 2,
):
    """
    parquet_path: path to the parquet file containing the line list
    metadata_path: path to the metadata JSON file containing min/max halfwidths and T_values
    T: temperature in K
    abundances: 
        If None: Natural abundances are used
        If float: Natural abundances are scaled by this factor, and the rest is assumed to be foreign broadening by air.
        If dict: The dict should map local_iso_id to mole fraction (i.e. natural abundance is ignored). The rest is assumed to be foreign broadening by air.
    wavenumber_begin: beginning of the wavenumber grid in cm^-1
    wavenumber_end: end of the wavenumber grid in cm^-1
    wavenumber_step: step size of the wavenumber grid in cm^-1 (no support for non-uniform grids)
    n_width_bins: number of bins to use for halfwidth binning (default 128)
    batch_size: number of lines to process in each batch (default 16384 * 2)

    Note: To make a corresponding run in hapi, abundances affects both 'Diluent' and 'Components'
    """

    global t_handle_rows, t_accumulate, lines_handled
    t_handle_rows, t_accumulate = 0.0, 0.0
    lines_handled = 0

    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    
    Ms = jnp.array([M for (M,I) in metadata["molecule_id_pairs"]])
    Is = jnp.array([I for (M,I) in metadata["molecule_id_pairs"]])
    only_one_molecule = len(jnp.unique(jnp.array(Ms))) == 1

    assert(only_one_molecule), "This function was only implemented for tables with a single molecule (multiple isotopologues are possible)"

    T_i = search_sorted_nearest_jax(jnp.array(metadata["T_values"]), T)

    min_halfwidth = metadata['min_halfwidth'][T_i] * p_total / PREF ##scale according to pressure, since the metadata was computed at 1 atm. It could also be tabulated based on mole fraction, but we just take the most extreme
    max_halfwidth = metadata['max_halfwidth'][T_i] * p_total / PREF

    hwgrid = halfwidth_grid(min_halfwidth, max_halfwidth, n_width_bins)
    wngrid = wavenumber_grid(wavenumber_begin, wavenumber_end, wavenumber_step)
    
    ## hitran stores the sw with scaling according to natural abundance; when nothing is specified, it multiplies Sw by 1.
    ## They must be rescaled according to the desired abundances
    abundance_factors = np.full(len(Is) + 1, jnp.nan) # +1 because local_iso_id starts at 1, not 0. We will not use index 0, but it is easier to just leave it as NaN than to shift everything down by 1.

    if abundances is None: #stick to natural abundances
        abundance_factors[1:] = 1.0
        air_fraction = 0.0
        

    elif isinstance(abundances, float):
        #assume the gas exists according to its natural abundance, but the total mole fraction of the gas is abundances. The rest is air.
        abundance_factors[1:] = abundances
        air_fraction = 1.0 - abundances

    
    elif isinstance(abundances, dict) and all(isinstance(k, int) for k in abundances.keys()):
        #assume the dictionary states a per-isotopologue abundance (local_iso_id -> mole_fraction), and that the rest is air.
        abundance_factors[1:] = np.array(v / abundance(Ms[0], I) for I,v in abundances.items()) #divide by natural abundance to get the abundance factor
        air_fraction = 1.0 - sum(abundances.values())
    
    else:
        raise ValueError("abundances must be None, a float, or a dict of local_iso_id -> mole_fraction")

    abundance_factors = jnp.array(abundance_factors)
    molec_id = Ms[0] #we only support a single molecule for now, so we can just take the first one
    
    handle_batch, spectrum_bin_space_total = make_batch_handler(
        T,
        p_total,
        molec_id,
        abundance_factors,
        air_fraction,
        hwgrid,
        wngrid
    )

    

    parquet = pq.ParquetFile(parquet_path)


    lines_processed = 0
    last_print_time = time.time()
    compute_time = 0.0
    for batch in parquet.iter_batches(batch_size=batch_size, columns = ["sw", "elower", "nu", "gamma_air", "gamma_self", "delta_air", "n_air", "local_iso_id"]):

        
        nu = batch.column("nu").to_numpy()
        if nu[0] > wngrid.max_wn_to_consider or nu[-1] < wngrid.min_wn_to_consider:
            continue #no lines in this batch are relevant

        sw = batch.column("sw").to_numpy()
        elower = batch.column("elower").to_numpy()
        gamma_air = batch.column("gamma_air").to_numpy()
        gamma_self = batch.column("gamma_self").to_numpy()
        delta_air = batch.column("delta_air").to_numpy()
        n_air = batch.column("n_air").to_numpy()
        local_iso_id = batch.column("local_iso_id").to_numpy()

        t = time.time()
        spectrum_bin_space_total = handle_batch(spectrum_bin_space_total, sw, elower, nu, gamma_air, gamma_self, delta_air, n_air, local_iso_id)
        compute_time += time.time() - t

        lines_processed += len(sw) #only counting actual batches

        if time.time() - last_print_time >= 10:
            last_print_time = time.time()
            print(f"Processed {lines_processed} lines in {compute_time:.2f}s ({lines_processed / compute_time:.2f} lines/s)")


    #True lorentz profiles
    #lorentz profile: L(nu) = 1 / pi * gamma / ((nu - nu0)^2 + gamma^2)
    #here gamma will be the representative halfwidths for each bin
    #nu is the wavenumber, nu0 is the shifted line center. Thus we only care about the offset delta_nu = nu - nu0
    #For DCT, we only need to evaluate half the profile. We evaluate the right, i.e. delta_nu >= 0. We compute the half-profile on the full spectrum, even though it will be near-zero for large values
    delta_nu = jnp.arange(wngrid.wavenumber_count_ext) * wavenumber_step
    lorentz_half = 1 / jnp.pi * hwgrid.halfwidths / (delta_nu[:, None] ** 2 + hwgrid.halfwidths[None, :] ** 2) #wavenumber_count_ext x n_width_bins

    spectrum = dctr_raw_with_summing(spectrum_bin_space_total, lorentz_half) #this pads both, takes to idct-space, multiplies, goes back via dct, and returns the relevant (un-padded) part of the spectrum

    return wngrid, spectrum
