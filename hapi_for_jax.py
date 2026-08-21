## reimplement various hapi functionality in a JAX-friendly way

from unittest import case

import jax
import jax.numpy as jnp
from hapi import TIPS_2021_ISOT_HASH, TIPS_2021_ISOQ_HASH, ISO
import numpy as np

_eps = 1e-12

def _lagrange_eval(aa, x, y):
    # x,y are small arrays (len 3 or 4)
    # compute L_i = prod_{j!=i} (aa - x_j)/(x_i - x_j)
    # denom safety: replace zeros with eps
    def basis(i):
        xi = x[i]
        others = jnp.delete(x, i)
        nums = aa - others
        dens = xi - others
        dens = jnp.where(dens == 0.0, _eps, dens)
        return jnp.prod(nums / dens)
    L = jnp.array([basis(i) for i in range(x.shape[0])])
    return jnp.sum(L * y)

#this reimplements hapi.AtoB
def AtoB_jax(aa, A, B):
    # A,B: 1D ascending arrays; aa: scalar
    n = A.shape[0]

    k = jnp.searchsorted(A, aa, side="right")  # insertion index (0..n)
    # left edge -> use first 3 points
    def left(_):
        idx = jnp.array([0, 1, 2])
        return _lagrange_eval(aa, A[idx], B[idx])
    # right edge -> use last 3 points
    def right(_):
        idx = jnp.array([n-3, n-2, n-1])
        return _lagrange_eval(aa, A[idx], B[idx])
    # middle -> use 4 points around k-1 => indices j-1..j+2
    def middle(_):
        j = jnp.clip(k-1, 1, n-3)
        idx = jnp.array([j-1, j, j+1, j+2])
        return _lagrange_eval(aa, A[idx], B[idx])
    return jax.lax.cond(k < 2, left, lambda _: jax.lax.cond(k > n-2, right, middle, operand=None), operand=None)


def tuple_to_list_dict_jax(tuple_dict):
    keys = list(tuple_dict.keys())

    longest_value_length = max(len(val) for val in tuple_dict.values())

    Ms = jnp.array([M for M,I in keys])
    Is = jnp.array([I for M,I in keys])

    max_M = jnp.max(Ms)
    max_I = jnp.max(Is)

    dense_array = np.full((max_M + 1, max_I + 1, longest_value_length), jnp.nan)

    for (M, I), v in tuple_dict.items():
        dense_array[M, I, :len(v)] = v

    return jnp.array(dense_array)

def tuple_to_scalar_dict_jax(tuple_dict):
    keys = list(tuple_dict.keys())

    Ms = jnp.array([M for M,I in keys])
    Is = jnp.array([I for M,I in keys])

    max_M = jnp.max(Ms)
    max_I = jnp.max(Is)

    dense_array = np.full((max_M + 1, max_I + 1), jnp.nan)

    for (M, I), v in tuple_dict.items():
        dense_array[M, I] = v

    return jnp.array(dense_array)




#The original TIPS_2021_ISOT_HASH is a dictionary, indexed by (M, I)-tuples, which is not compatible with JAX.
#We replace by dense arrays, and mappings from M and I to the array indices.
TIPS_2021_ISOT_HASH_JAX = tuple_to_list_dict_jax(TIPS_2021_ISOT_HASH)
TIPS_2021_ISOQ_HASH_JAX = tuple_to_list_dict_jax(TIPS_2021_ISOQ_HASH)

def BD_TIPS_2021_JAX(M,I,T):
    # get temperature grid
    TT = TIPS_2021_ISOT_HASH_JAX[M, I]
    
    Tmin = jnp.nanmin(TT); Tmax = jnp.nanmax(TT)
    
    # check in temperature range
    in_bounds = jnp.logical_and(T>=Tmin, T<=Tmax)

    return jax.lax.cond(in_bounds, lambda: AtoB_jax(T,TT,TIPS_2021_ISOQ_HASH_JAX[M, I]), lambda: jnp.nan)
    
PYTIPS_jax = BD_TIPS_2021_JAX


def EnvironmentDependency_Intensity_jax(LineIntensityRef,T,Tref,SigmaT,SigmaTref,
                                    LowerStateEnergy,LineCenter):
    #reimplement hapi.EnvironmentDependency_Intensity in a JAX-friendly way, 
    # keeping everything in log space as long as possible to avoid overflow (JAX by default uses float32)

    const = float(1.4388028496642257)
    
    lognum = - const * LowerStateEnergy / T + jnp.log(-jnp.expm1(-const*LineCenter/T))
    logdenom = - const * LowerStateEnergy / Tref + jnp.log(-jnp.expm1(-const*LineCenter/Tref))

    LogLineIntensity = jnp.log(LineIntensityRef) + jnp.log(SigmaTref/SigmaT) + (lognum - logdenom) ##keep it in log for as long as possible to avoid overflow

    #now we have to leave log space to return the actual line intensity
    #in case LineIntensityRef is zero, we want to return zero instead of possibly NaN or Inf
    return jnp.where(LineIntensityRef == 0.0, 0.0, jnp.exp(LogLineIntensity))