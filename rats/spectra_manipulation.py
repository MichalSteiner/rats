"""
This module provides functions for manipulating spectra, including extracting regions, velocity folding, and normalizing spectra.

Functions:
- extract_region_in_list(spectrum_list: sp.SpectrumList, region: sp.SpectralRegion) -> sp.SpectrumList:
    Extracts a specific region from a list of spectra.

- extract_region_in_spectrum(spectrum: sp.Spectrum1D, region: sp.SpectralRegion) -> sp.Spectrum1D:
    Extracts a specific region from a single spectrum.

- velocity_fold_spectrum_list(spectrum_list: sp.SpectrumList, lines: list) -> tuple[sp.SpectrumList, sp.SpectrumList]:
    Velocity folds a list of spectra based on given lines.

- velocity_fold_single_spectrum(spectrum: sp.Spectrum1D, lines: list) -> tuple[sp.Spectrum1D, sp.SpectrumList]:
    Velocity folds a single spectrum based on given lines.

- normalize_spectrum(spectrum: sp.Spectrum1D) -> sp.Spectrum1D:
    Normalizes a single spectrum.

- normalize_spectrum_list(spectrum_list: sp.SpectrumList) -> sp.SpectrumList:
    Normalizes a list of spectra.
"""

# %% Importing libraries
import astropy.nddata
import specutils as sp
import astropy
from itertools import pairwise
import numpy as np
import rats.parameters as para
import rats.spectra_manipulation_subroutines.calculation as smcalc
import astropy.units as u
from functools import singledispatch
from rats.StarRotator.StarRotator import StarRotator
from pathos.multiprocessing import Pool
from itertools import repeat
from copy import deepcopy
import astropy.constants as con
from scipy.interpolate import CubicSpline
import warnings
import scipy as sci
import pandas as pd
from rats.utilities import time_function, save_and_load, progress_tracker, disable_func, skip_function, default_logger_format
from typing import Any
import logging
import polars as pl

logger = logging.getLogger(__name__)
logger = default_logger_format(logger)


@progress_tracker
@time_function
def sigma_clipping_list(spectrum_list: sp.SpectrumList,
                        num_of_sigma: float = 5,
                        window_size: int = 1000
                        ) -> sp.SpectrumList:
    """
    Clips the spectrum list by number of sigma.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list to sigma-clip.
    num_of_sigma : float, optional
        Number of sigma to clip by, by default 5
    window_size : int, optional
        Size of the rolling window, by default 1000.

    Returns
    -------
    new_spectrum_list : sp.SpectrumList
        Sigma-clipped spectrum list.
    """
    new_spectrum_list = sp.SpectrumList()

    for item in spectrum_list:
        new_spectrum = _sigma_clipping_spectrum(item,
                                                num_of_sigma=num_of_sigma,
                                                window_size=window_size)
        new_spectrum_list.append(new_spectrum)

    return sp.SpectrumList(new_spectrum_list)


def _sigma_clipping_spectrum(spectrum: sp.Spectrum1D | sp.SpectrumCollection,
                             num_of_sigma: float,
                             window_size: int = 500,
                             ) -> sp.Spectrum1D | sp.SpectrumCollection:
    """
    Sigma clipping of single spectrum. The rolling window is of size 500 by default.

    Parameters
    ----------
    spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Spectrum to sigma-clip.
    num_of_sigma : float
        Number of sigma to sigma clip by.
    window_size : int, optional
        Size of the rolling window, by default 500.

    Returns
    -------
    new_spectrum : sp.Spectrum1D | sp.SpectrumCollection
        New spectrum which has been sigma clipped by.
    """
    flux = pl.Series('flux', spectrum.flux.value).fill_nan(None)
    while True:
        rolling_std = flux.rolling_std(window_size=window_size, center=True, min_periods=1
                                       ) * num_of_sigma
        rolling_median = flux.rolling_median(window_size=window_size, center=True, min_periods=1
                                             )
        new_flux = np.where(abs(flux - rolling_median) < rolling_std,
                            flux,
                            np.nan
                            )

        if sum(np.isnan(flux.to_numpy())) == sum(np.isnan(new_flux)):
            break
        else:
            flux = pl.Series('flux', new_flux).fill_nan(None)

    if isinstance(spectrum, sp.Spectrum1D):
        new_spectrum = sp.Spectrum1D(
            spectral_axis=spectrum.spectral_axis,
            flux=new_flux * spectrum.flux.unit,
            uncertainty=spectrum.uncertainty,
            mask=np.isnan(new_flux),
            meta=spectrum.meta,
        )
    elif isinstance(spectrum, sp.SpectrumCollection):
        raise NotImplementedError(
            'Please test whether this implementation works.')
        new_spectrum = sp.SpectrumCollection(
            spectral_axis=spectrum.spectral_axis,
            flux=new_flux,
            uncertainty=spectrum.uncertainty,
            mask=np.isnan(new_flux),
            meta=spectrum.meta,
        )
    else:
        raise TypeError('Unsupported spectrum type.')
    return new_spectrum


# %% Masking values below a flux threshold
def mask_flux_below_threshold_in_list(spectrum_list: sp.SpectrumList,
                                      threshold: float = 100,
                                      polynomial_order: int = 6,
                                      execute: bool = True) -> sp.SpectrumList:
    """
    Masks flux below a certain threshold in the spectrum list.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list for which to mask flux below the threshold.
    threshold : float, optional
        Threshold below which to mask the flux, by default 100.
    polynomial_order : int, optional
        Order of the polynomial to fit for the threshold, by default 6.
    execute : bool, optional
        Whether to execute the mask, by default True. Otherwise, the mask is only saved in the mask keyword.

    Returns
    -------
    sp.SpectrumList
        Spectrum list with flux below the threshold masked.
    """
    new_spectrum_list = sp.SpectrumList()

    for spectrum in spectrum_list:
        new_spectrum_list.append(
            smcalc._mask_flux_below_threshold(spectrum=spectrum,
                                              threshold=threshold,
                                              polynomial_order=polynomial_order)
        )
    if execute:
        new_spectrum_list = execute_mask_in_list(new_spectrum_list)
    return sp.SpectrumList(new_spectrum_list)

# %% Masking non-photon noise dominated pixels
def mask_non_photon_noise_dominated_pixels_in_list(spectrum_list: sp.SpectrumList,
                                                   threshold: float = 0.5,
                                                   execute: bool = True) -> sp.SpectrumList:
    """
    Give a spectra list an updated mask to mask the non-photon noise dominated pixels.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectra list for which to find the mask.
    threshold : float, optional
        Threshold by which to mask, by default 0.5. This masks pixels that have 50% structure of non-photon noise. The factor is a percentage of how much "domination" should the non-photon noise sources have. For example, to get a 10% mask (pixels with non-photon noise on the order of magnitude as the photon noise), threshold = 0.1.
    execute : bool, optional
        Whether to execute the mask, by default True. Otherwise the mask is only saved in the mask keyword

    Returns
    -------
    spectrum_list : sp.SpectrumList
        Spectra list object with updated mask attribute.
    """
    new_spectrum_list = sp.SpectrumList()

    for spectrum in spectrum_list:
        new_spectrum_list.append(
            smcalc._mask_non_photon_noise_dominated_pixels_in_spectrum(spectrum=spectrum,
                                                                       threshold=threshold)
        )
    if execute:
        new_spectrum_list = execute_mask_in_list(new_spectrum_list)
    return sp.SpectrumList(new_spectrum_list)

# %% Execute masks in spectrum list
def execute_mask_in_list(spectrum_list: sp.SpectrumList) -> sp.SpectrumList:
    """
    Executes the mask for each spectrum in the spectrum list.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list for which to execute the mask.

    Returns
    -------
    sp.SpectrumList
        Spectrum list with executed masks.
    """

    new_spectrum_list = sp.SpectrumList()
    for spectrum in spectrum_list:
        new_spectrum_list.append(
            smcalc._execute_mask_in_spectrum(spectrum=spectrum)
        )

    return sp.SpectrumList(new_spectrum_list)


# %% custom_transmission_units
def custom_transmission_units(system_parameters: para.SystemParametersComposite
                              ) -> tuple[u.Equivalency,
                                         u.Unit | u.IrreducibleUnit,
                                         u.Unit | u.IrreducibleUnit,
                                         u.Unit | u.IrreducibleUnit,
                                         u.Unit | u.IrreducibleUnit,
                                         u.Unit | u.IrreducibleUnit]:
    """
    Defines transmission spectrum specific units for given planet. Conversion equations are available at https://www.overleaf.com/read/gkdtkqvwffzn

    Parameters
    ----------
    sys_para : SystemParameters
        System parameters of given system..

    Returns
    -------
    equivalency : Equivalency
        Equivalency between the unit system (see below definitions).
    F_lam : u.Unit
        Standard way of representing transmission spectrum as (1- atmospheric absorption).
    R : u.Unit
        Atmospheric absorption only. No signal should be centered at 0, absorption signal should go up.
    R_plam : u.Unit
        Absorption in units of planetary radius. No atmosphere should be centered at Rp value, atmospheric signal is aiming up
    delta_lam : u.Unit
        Transit depth like units. No atmosphere should be centered at transit depth (delta) value (represented as number, not percentage). Atmospheric signal is aiming up.
    H_num : u.Unit
        Number of atmospheric scale heights

    """
    # Constants for given system
    Rp = system_parameters.Planet.radius.data * system_parameters.Planet.radius.unit # type: ignore
    Rs = system_parameters.Star.radius.data * system_parameters.Star.radius.unit # type: ignore
    system_parameters._calculate_atmospheric_scale_height()
    H = system_parameters.Planet.atmospheric_scale_height.convert_unit_to(u.km).data * u.km  # In km type: ignore
    rat = (Rs / Rp).decompose().value  # There is a rat in my code, oh no! type: ignore
    Rp_km = Rp.to(u.km).value  # Planet radius in km type: ignore

    # Definition of units
    F_lam = u.def_unit(['', 'T', 'Transmitance', 'Transmitted flux'])
    R = u.def_unit(['', 'R', 'Excess atmospheric absorption', 'A'])
    R_plam = u.def_unit(['Rp', 'Planetary radius'])
    delta_lam = u.def_unit(['', 'Wavelength dependent transit depth'])
    H_num = u.def_unit(['', 'Number of scale heights'])

    equivalency_transmission = u.Equivalency(
        [
            # Planetary radius (white-light radius assumed)
            (F_lam, R_plam,
                lambda x: rat * (1-x+x/rat**2)**(1/2),
                lambda x: (x**2 - rat**2)/(1-rat**2)
             ),
            # R = (1- Flam)
            (F_lam, R,
             lambda x: 1-x,
             lambda x: 1-x
             ),
            # Transit depth
            (F_lam, delta_lam,
             lambda x: 1-x+x*rat**(-2),
             lambda x: (x-1)/(-1+rat**(-2))
             ),
            # R to planetary radius
            (R, R_plam,
             lambda x: rat * np.sqrt(x + rat**(-2) - x*rat**(-2)),
             lambda x: (x**2-1) / (rat**2 - 1)
             ),
            # R to transit depth
            (R, delta_lam,
             lambda x: x + rat**(-2) - rat**(-2)*x,
             lambda x: (x-rat**(-2)) / (1-rat**(-2))
             ),
            # Rp_lam to transit depth
            (R_plam, delta_lam,
             lambda x: x**2 * (rat**(-2) - 1) / (1-rat**(2)),
             lambda x: np.sqrt(
                 (x*(1-rat**2) + rat**2 - rat**(-2)) / (rat**(-2)-1))
             ),
            # H_num
            (F_lam, H_num,
             lambda x: (rat * (1-x+x/rat**2)**(1/2)-1)/H,
             lambda x: ((x*H+1)**2*rat**(-2)-(1))/(-1+rat**(-2))
             ),
            (R, H_num,
             lambda x: 1-((rat * (1-x+x/rat**2)**(1/2)-1)/H),
             lambda x: 1-((x*H+1)**2*rat**(-2)-(1))/(-1+rat**(-2))
             ),
            # Use this equivalency, please
            (R_plam, H_num,
             lambda x: (x-1)*Rp_km/H,
             lambda x: (x*H / Rp_km)+1
             ),
            (delta_lam, H_num,
             lambda x: (rat*x**(1/2)-1)/H,
             lambda x: (x*H+1)**2*rat**(-2)
             ),
        ],
        "Transmission",
    )

    return equivalency_transmission, F_lam, R, R_plam, delta_lam, H_num

# %% extract_subregion
def _extract_subregion(spectrum: sp.Spectrum1D,
                       subregion: sp.SpectralRegion) -> np.ndarray:
    """
    Convenience function that extracts indices of given subregion

    Parameters
    ----------
    spectrum : sp.Spectrum1D
        Spectrum from which to extract the subspectrum.
    subregion : sp.SpectralRegion
        Subregion of sp.SpectralRegion with size of 1.

    Returns
    -------
    ind : np.ndarray
        Indices of which pixels to include.

    """
    ind = np.where(
        np.logical_and(
            spectrum.spectral_axis > subregion.lower,
            spectrum.spectral_axis < subregion.upper,
        )
    )
    return np.array(ind)

# %% extract_region
def extract_region_in_spectrum(spectrum: sp.Spectrum1D,
                               spectral_region: sp.SpectralRegion) -> sp.Spectrum1D:
    """
    Extract region from spectrum

    Parameters
    ----------
    spectrum : sp.Spectrum1D
        Spectrum from which to extract the subspectrum..
    spectral_region : sp.SpectralRegion
        Spectral region from which to take the subspectrum.

    Returns
    -------
    cut_spectrum : sp.Spectrum1D
        Cut spectrum with spectral_region.

    """
    ind = np.array([], dtype=int)

    for subregion in spectral_region:  # Extract all indices
        ind = np.append(ind, (_extract_subregion(spectrum, subregion)))
    cut_spectrum = sp.Spectrum1D(  # Create new spectrum with old parameters
        spectral_axis=spectrum.spectral_axis[ind],
        flux=spectrum.flux[ind],
        uncertainty=spectrum.uncertainty[ind],
        mask=spectrum.mask[ind].copy(),
        meta=spectrum.meta,
    )

    return cut_spectrum
# %% extract_region_list
def extract_region_in_list(spectrum_list: sp.SpectrumList,
                           spectral_region: sp.SpectralRegion) -> sp.SpectrumList:
    """
    Extracts region of wavelength from list of spectra

    Parameters
    ----------
    spec_list : sp.SpectrumList
        Spectra list to extract region from.
    spectral_region : sp.SpectralRegion
        Spectral region which to include in the spectrum.

    Returns
    -------
    new_spectrum_list : sp.SpectrumList
        Cutted spectrum list based on spectral region.

    """
    new_spectrum_list = sp.SpectrumList()
    for item in spectrum_list:
        new_spectrum_list.append(
            extract_region_in_spectrum(item, spectral_region)
        )
    return sp.SpectrumList(new_spectrum_list)

# %% extract_sgl_order
def extract_single_order(spectrum_collection: sp.SpectrumCollection,
                         order: int) -> sp.SpectrumList:
    """
    Extract specific order from spectrum collection.

    Parameters
    ----------
    spectrum_collection : sp.SpectrumCollection
        Spectrum collection from which to extract the order.
    order : int
        Order to extract. Note that the order is 0-indexed.

    Returns
    -------
    sp.SpectrumList
        Spectrum list with the extracted order.
    """
    spectrum_list = sp.SpectrumList()
    for spectrum in spectrum_collection:
        if spectrum.meta is None:
            raise TypeError(f"Meta attribute is None for item: {spectrum}")
        else:
            spectrum.meta.update({'S_N': spectrum.meta['S_N_all'][order]})
        spectrum_list.append(spectrum[order])
    return spectrum_list

# %% extract_orders_ESPRESSO
def extract_orders_ESPRESSO(spectrum_list: sp.SpectrumCollection,
                            orders: list[int]) -> sp.SpectrumList:
    """
    Extract specific orders from spectrum collection (For ESPRESSO double orders).

    Parameters
    ----------
    spectrum_list : sp.SpectrumCollection
        Spectrum collection from which to extract the orders.
    orders : list[int]
        List of orders to extract. WARNING: ESPRESSO orders are from 1 to 170, while sp.SpectrumCollection works from 0 to 169.

    Returns
    -------
    sp.SpectrumList
        Spectrum list with the extracted orders.
    """
    spec_list = sp.SpectrumList()
    for spectrum in spectrum_list:
        if spectrum.meta is None:
            raise TypeError(f"Meta attribute is None for item: {spectrum}")
        
        for order in orders:
            spectrum.meta.update({'S_N': spectrum.meta['S_N_all'][order]})
            spec_list.append(spectrum[order-1])
    return spec_list

# %% determine_rest_frame
def _determine_rest_frame(spectrum: sp.Spectrum1D | sp.SpectrumCollection):
    """
    Determine rest frame for given spectrum based on the velocities corrected.

    Parameters
    ----------
    spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Spectrum for which to determine the rest frame.

    Changes
    -------
    meta['RF'] : str
        Changed to estimated rest frame ('Earth', 'Barycenter_Sol', 'Sun', 'Barycenter_Star', 'Star', 'Planet').
    """
    if spectrum.meta is None:
            raise TypeError(f"Meta attribute is None for item: {spectrum}")
    
    test_meta = [spectrum.meta['BERV_corrected'],
                 spectrum.meta['v_sys_corrected'],
                 spectrum.meta['v_star_corrected'],
                 spectrum.meta['v_planet_corrected']
                 ]
    if test_meta == [True, False, False, False]:
        spectrum.meta['RF'] = 'Earth'
    elif test_meta == [False, False, False, False]:
        spectrum.meta['RF'] = 'Barycenter_Sol'
    elif test_meta == [False, True, False, False]:
        spectrum.meta['RF'] = 'Barycenter_Star'
    elif test_meta == [False, False, True, False] or test_meta == [False, True, True, False]:
        spectrum.meta['RF'] = 'Star'
    elif test_meta == [False, False, False, True] or test_meta == [False, True, False, True]:
        spectrum.meta['RF'] = 'Planet'
    else:
        logger.warning('Automatic rest frame finding routine failed.')
        logger.warning('    RF keyword changed to "undefined"')
        spectrum.meta['RF'] = 'undefined'
    return

# %% print_info
def print_info_spectrum_list(spectrum_list: sp.SpectrumList) -> None:
    """
    Print number indexes information about the spectra in the list.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list for which to print info.

    Returns
    -------
    None
    """
    logger.print('='*30) # type: ignore
    for item in spectrum_list:
        logger.print( # type: ignore
            f'Night: {item.meta["Night"]} | #Night: {item.meta["Night_num"]} | #Spectrum_in_night: {item.meta["Night_spec_num"]} | #Spectrum: {item.meta["Spec_num"]}')
    logger.print('='*30) # type: ignore
    return None

# %% tie_wlg
def tie_wavelengths(model: astropy.modeling.models.Gaussian1D) -> astropy.modeling.models.Gaussian1D: # type: ignore
    """
    Ties wavelengths between Na D1 and D2 lines given a model.

    Parameters
    ----------
    model : astropy.modeling.models.Gaussian1D
        Gaussian model to tie wavelengths for.

    Returns
    -------
    model : astropy.modeling.models.Gaussian1D
        Model with tied wavelengths.
    """
    # TODO Move to spectra_manipulation_routines.models
    model.mean_1 = model.mean_0 + (5895.924 - 5889.950)
    return model

# %% get_sublist
def get_sublist(spectrum_list: sp.SpectrumList,
                key: str,
                value: Any,
                mode: str = 'normal'
                ) -> sp.SpectrumList:
    """
    Returns a filtered sublist. Depending on the mode, it will return spectra with:
        mode= 'normal' (or 'equal'):
            spectrum.meta[key] == value
        mode= 'less':
            spectrum.meta[key] < value
        mode= 'more':
            spectrum.meta[key] > value
        mode= 'non-equal'
            spectrum.meta[key] != value

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list to filter through
    key : str
        Key of the meta parameter to filter with.
    value : Any
        Which value to filter by in the spectrum.meta[key]
    mode : str, optional
        Mode of the condition filter, by default 'normal'. Options are 'normal', 'less', 'more', 'non-equal'

    Returns
    -------
    new_spectrum_list : sp.SpectrumList
        Filtered spectrum list.
    """
    # CLEANME

    new_spectrum_list = spectrum_list.copy()

    # For single value extraction
    if (mode == 'normal') or (mode == 'equal'):
        for item in spectrum_list:
            if item.meta[key] != value:
                new_spectrum_list.remove(item)
    # For values smaller than value
    elif mode == 'less':
        for item in spectrum_list:
            if item.meta[key] > value:
                new_spectrum_list.remove(item)
    # For values higher than value
    elif mode == 'more':
        for item in spectrum_list:
            if item.meta[key] < value:
                new_spectrum_list.remove(item)
    # For values that are non-equal to value
    elif mode == 'non-equal':
        for item in spectrum_list:
            if item.meta[key] == value:
                new_spectrum_list.remove(item)
    return sp.SpectrumList(new_spectrum_list)

# %% binning_spectrum
def binning_spectrum(spectrum: sp.Spectrum1D,
                     bin_factor: int = 10,
                     as_spectrum: bool = False) -> sp.Spectrum1D | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bins a input spectrum by bin_factor*pixels

    Parameters
    ----------
    spectrum : sp.Spectrum1D
        Input spectrum to bin.
    bin_factor : int, optional
        How many pixels we want to bin by. The default is 10.

    Returns
    -------
    x
        x values of the binned spectrum.
    y
        y values of the binned spectrum.
    y_err
        y_err values of the binned spectrum.

    """

    num_bins = round(spectrum.spectral_axis.shape[0] / bin_factor)

    x = sci.stats.binned_statistic(
        spectrum.spectral_axis, spectrum.spectral_axis, statistic=np.nanmean, bins=num_bins)

    y = sci.stats.binned_statistic(
        spectrum.spectral_axis, spectrum.flux, statistic=np.nanmean, bins=num_bins)

    y_err = sci.stats.binned_statistic(
        spectrum.spectral_axis, spectrum.uncertainty.array, statistic=smcalc._error_bin, bins=num_bins)
    
    if as_spectrum:
        if spectrum.meta is None:
            new_meta = {}
        else:
            new_meta = spectrum.meta
    
        
        mask = np.isfinite(x.statistic)
        binned_spectrum = sp.Spectrum1D(
            spectral_axis=x.statistic[mask] * spectrum.spectral_axis.unit,
            flux=y.statistic[mask] * spectrum.flux.unit,
            uncertainty=astropy.nddata.StdDevUncertainty(
                y_err.statistic[mask]),
            meta=new_meta.update(
                {'binning_factor': bin_factor}
            )
        )
        return binned_spectrum
    else:
        return x.statistic, y.statistic, y_err.statistic



def finder(array_original: np.ndarray,
           array_shifted: np.ndarray) -> np.ndarray:
    """
    Find indices in array_shifted that correspond to the closest matching values in array_original.

    Parameters
    ----------
    array_original : np.ndarray
        The reference array to match against, must be sorted in ascending order.
    array_shifted : np.ndarray
        The array containing values to be matched with array_original.

    Returns
    -------
    np.ndarray
        An array of indices from array_shifted where values most closely match 
        values in array_original. Only returns indices for values that fall within 
        the range of array_original.
    """
    duplicates = np.searchsorted(array_original, array_shifted)
    unique = np.unique(duplicates)
    unique = unique[unique < array_original.shape[0]]
    closest_indices = np.zeros(unique.shape[0])
    for idx, value in enumerate(unique):
        bw = np.argmin(np.abs(array_original[value] - array_shifted[duplicates == value]))
        tt = duplicates == value
        closest_indices[idx] = np.where(tt == True)[0][bw]
    return closest_indices

# %% shift_spectrum

# def _shift_spectrum(spectrum: sp.Spectrum1D | sp.SpectrumCollection,
#                     velocities: list
#                     ) -> sp.Spectrum1D | sp.SpectrumCollection:
#     """
#     Shifts spectrum by a list of velocities.
#     Parameters
#     ----------
#     spectrum : sp.Spectrum1D | sp.SpectrumCollection
#         Spectrum to shift. The output will be the same as input.
#     velocities : list
#         Velocity list to shift by. Must be a list of astropy Quantities in the units of velocity.
#     Returns
#     -------
#     new_spectrum : sp.Spectrum1D | sp.SpectrumCollection
#         Shifted spectrum, interpolated to the old wavelength grid.
#     """
#     if spectrum.spectral_axis is None:
#         raise ValueError('The spectral axis is not defined.')
#     else:
#         if spectrum.spectral_axis.unit is None:
#             raise ValueError('The spectral axis unit is not defined.')
#     # If spectral axis is in velocity space
#     if spectrum.spectral_axis.unit.is_equivalent(u.km / u.s): #type: ignore
#         new_x_axis = spectrum.spectral_axis.to_value(u.km / u.s) #type: ignore
#         for velocity in velocities:
#             new_x_axis = new_x_axis + velocity.to(u.km / u.s).value #type: ignore
#     # If spectral axis is in wavelength space
#     elif spectrum.spectral_axis.unit.is_equivalent(u.AA): #type: ignore
#         # Initiation of the term (1 since we are dividing/multiplying the term)
#         term = 1
#         # To factor all velocities (replace with relativistic one?)
#         for velocity in velocities:
#             # Divide as the velocities are in opposite sign
#             term = term / (1 + velocity.to(u.m / u.s) / con.c) #type: ignore
#         new_x_axis = spectrum.spectral_axis * term
#     else:
#         raise ValueError(
#             f'The unit of velocities is wrong. The units of velocities is {[velocity.unit.is_equivalent(u.AA) for velocity in velocities]}') #type: ignore
#     # Mask handling
#     # Combine the mask arrays of flux and errors
#     mask_flux = ~np.isfinite(spectrum.flux)
#     if spectrum.uncertainty is not None:
#         mask_err = ~np.isfinite(spectrum.uncertainty.array)
#         mask = np.logical_or(mask_flux, mask_err)
#         interpolate_error = sci.interpolate.CubicSpline(new_x_axis[~mask],
#                                                 spectrum.uncertainty.array[~mask]**2,
#                                                 extrapolate=False)
#     else:
#         mask = mask_flux
#         raise ValueError('The uncertainty is not defined.')
#     interpolate_flux = sci.interpolate.CubicSpline(new_x_axis[~mask],
#                                                     spectrum.flux[~mask],
#                                                     extrapolate=False)
#     new_flux = interpolate_flux(spectrum.spectral_axis)
#     import warnings
#     with warnings.catch_warnings():
#         warnings.simplefilter("ignore")
#         new_uncertainty = np.sqrt(interpolate_error(spectrum.spectral_axis))
#     new_mask_flux = np.isnan(new_flux)
#     new_mask_err = np.isnan(new_uncertainty)
#     new_mask = np.logical_or(new_mask_flux, new_mask_err)
#     new_uncertainty = astropy.nddata.StdDevUncertainty(
#         new_uncertainty)  # Interpolate on the old wave_grid
#     # Create new spectrum
#     if isinstance(spectrum, sp.Spectrum1D):
#         new_spectrum = sp.Spectrum1D(
#             spectral_axis=spectrum.spectral_axis,
#             flux=new_flux * spectrum.flux.unit,
#             uncertainty=new_uncertainty,
#             meta=spectrum.meta.copy() if spectrum.meta else {},
#             mask=new_mask,
#         )
#     elif isinstance(spectrum, sp.SpectrumCollection):
#         logger.warning(
#             'Spectral Collection format has been untested, please verify')
#         new_spectrum = sp.SpectrumCollection(
#             spectral_axis=spectrum.spectral_axis,
#             flux=new_flux * spectrum.flux.unit,
#             uncertainty=new_uncertainty,
#             meta=spectrum.meta.copy() if spectrum.meta else {},
#             mask=new_mask,
#         )
#         logger.info('Finished correctly')
#     if sum(mask) != 0:
#         masking_region = mask_shift(
#             new_x_axis,
#             mask
#         )
#         new_spectrum = exciser_fill_with_nan(new_spectrum, masking_region)
#     return new_spectrum


# def mask_shift(new_x_axis: sp.SpectralAxis, mask: np.ndarray) -> sp.SpectralRegion:
#     """
#     Adjusts the mask to the new x-axis and creates a SpectralRegion object.
#     Parameters:
#     new_x_axis (Any): The new x-axis with bin edges.
#     mask (np.ndarray): A boolean array indicating the mask.
#     Returns:
#     sp.SpectralRegion: The combined spectral region after applying the mask shift.
#     """
#     bin_edges = np.array(new_x_axis.bin_edges) * new_x_axis.bin_edges.unit
#     a, b = bin_edges[:-1][mask], bin_edges[1:][mask]
#     test_mask = a - np.roll(b, 1) == 0
#     left_regions, right_regions = a[~test_mask], np.roll(
#         np.roll(b, 1)[~test_mask], -1)
#     masking_region = sp.SpectralRegion(left_regions[0], right_regions[0])
#     for left, right in zip(left_regions[1:], right_regions[1:]):
#             masking_region += sp.SpectralRegion(left, right)
#     return masking_region




############## TEST MASK SHIFTING VAULATO


def mask_shift(new_x_axis: sp.SpectralAxis, mask: np.ndarray, n_expand: int = 5) -> sp.SpectralRegion:
    """
    Adjusts the mask to the new x-axis and creates a SpectralRegion object.
    Parameters:
    new_x_axis (Any): The new x-axis with bin edges.
    mask (np.ndarray): A boolean array indicating the mask.
    n_expand (int): Number of pixels to expand the mask on each side.
    Returns:
    sp.SpectralRegion: The combined spectral region after applying the mask shift.
    """
    # First expand the mask by n pixels
    if n_expand > 0:
        from scipy.ndimage import binary_dilation
        structure = np.ones(2 * n_expand + 1)  # Dilation kernel
        mask = binary_dilation(mask, structure=structure)
    bin_edges = np.array(new_x_axis.bin_edges) * new_x_axis.bin_edges.unit
    a, b = bin_edges[:-1][mask], bin_edges[1:][mask]
    test_mask = a - np.roll(b, 1) == 0
    left_regions, right_regions = a[~test_mask], np.roll(
        np.roll(b, 1)[~test_mask], -1)
    masking_region = sp.SpectralRegion(left_regions[0], right_regions[0])
    for left, right in zip(left_regions[1:], right_regions[1:]):
        masking_region += sp.SpectralRegion(left, right)
    return masking_region

def _shift_spectrum(spectrum: sp.Spectrum1D | sp.SpectrumCollection,
                    velocities: list
                    ) -> sp.Spectrum1D | sp.SpectrumCollection:
    """
    Shifts spectrum by a list of velocities.
    Parameters
    ----------
    spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Spectrum to shift. The output will be the same as input.
    velocities : list
        Velocity list to shift by. Must be a list of astropy Quantities in the units of velocity.
    Returns
    -------
    new_spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Shifted spectrum, interpolated to the old wavelength grid.
    """
    if spectrum.spectral_axis is None:
        raise ValueError('The spectral axis is not defined.')
    else:
        if spectrum.spectral_axis.unit is None:
            raise ValueError('The spectral axis unit is not defined.')
    # If spectral axis is in velocity space
    if spectrum.spectral_axis.unit.is_equivalent(u.km / u.s): #type: ignore
        new_x_axis = spectrum.spectral_axis.to_value(u.km / u.s) #type: ignore
        for velocity in velocities:
            new_x_axis = new_x_axis + velocity.to(u.km / u.s).value #type: ignore
    # If spectral axis is in wavelength space
    elif spectrum.spectral_axis.unit.is_equivalent(u.AA): #type: ignore
        # Initiation of the term (1 since we are dividing/multiplying the term)
        term = 1
        # To factor all velocities (replace with relativistic one?)
        for velocity in velocities:
            # Divide as the velocities are in opposite sign
            term = term / (1 + velocity.to(u.m / u.s) / con.c) #type: ignore
        new_x_axis = spectrum.spectral_axis * term
    else:
        raise ValueError(
            f'The unit of velocities is wrong. The units of velocities is {[velocity.unit.is_equivalent(u.AA) for velocity in velocities]}') #type: ignore
    # Mask handling
    # Combine the mask arrays of flux and errors
    mask_flux = ~np.isfinite(spectrum.flux)
    if spectrum.uncertainty is not None:
        mask_err = ~np.isfinite(spectrum.uncertainty.array)
        mask = np.logical_or(mask_flux, mask_err)
        interpolate_error = sci.interpolate.PchipInterpolator(new_x_axis[~mask],
                                                spectrum.uncertainty.array[~mask]**2,
                                                extrapolate=False)
    else:
        mask = mask_flux
        raise ValueError('The uncertainty is not defined.')
    interpolate_flux = sci.interpolate.PchipInterpolator(new_x_axis[~mask],
                                                spectrum.flux[~mask],
                                                extrapolate=False)
    new_flux = interpolate_flux(spectrum.spectral_axis)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new_uncertainty = np.sqrt(interpolate_error(spectrum.spectral_axis))
    new_mask_flux = np.isnan(new_flux)
    new_mask_err = np.isnan(new_uncertainty)
    new_mask = np.logical_or(new_mask_flux, new_mask_err)
    new_uncertainty = astropy.nddata.StdDevUncertainty(
        new_uncertainty)  # Interpolate on the old wave_grid
    # Create new spectrum
    if isinstance(spectrum, sp.Spectrum1D):
        new_spectrum = sp.Spectrum1D(
            spectral_axis=spectrum.spectral_axis,
            flux=new_flux * spectrum.flux.unit,
            uncertainty=new_uncertainty,
            meta=spectrum.meta.copy() if spectrum.meta else {},
            mask=new_mask,
        )
    elif isinstance(spectrum, sp.SpectrumCollection):
        logger.warning(
            'Spectral Collection format has been untested, please verify')
        new_spectrum = sp.SpectrumCollection(
            spectral_axis=spectrum.spectral_axis,
            flux=new_flux * spectrum.flux.unit,
            uncertainty=new_uncertainty,
            meta=spectrum.meta.copy() if spectrum.meta else {},
            mask=new_mask,
        )
        logger.info('Finished correctly')
    if sum(mask) != 0:
        masking_region = mask_shift(
            new_x_axis,
            mask,
            n_expand = 0
        )
        new_spectrum = exciser_fill_with_nan(new_spectrum, masking_region)
    return new_spectrum




# %% interpolate2commonframe
@singledispatch
def interpolate2commonframe(spectrum: sp.Spectrum1D | sp.SpectrumCollection,
                            new_spectral_axis: sp.spectra.spectral_axis.SpectralAxis) -> sp.Spectrum1D | sp.SpectrumCollection:
    """
    Interpolate spectrum to new spectral axis.

    If spectra have different length of spectral axis, apart of classical error propagation through np.sqrt(err_int(lambda)**2), a scaling factor of len(new_x_axis)/ (old_x_axis) is used. This ensures, that if we oversample the spectra, we scale the uncertainty respectivelly. 

    Parameters
    ----------
    spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Spectrum to interpolate to new spectral axis
    new_spectral_axis : sp.Spectrum1D.spectral_axis 
        Spectral axis to intepolate the spectrum to

    Returns
    -------
    new_spectrum : sp.Spectrum1D | sp.SpectrumCollection
        New spectrum interpolated to given spectral_axis
    """
    logger.critical('Spectra format is invalid.')
    raise ValueError('The spectrum format is invalid')


@interpolate2commonframe.register(sp.Spectrum1D)
def _interpolate2commonframe_1D(spectrum: sp.Spectrum1D,
                                new_spectral_axis: sp.spectra.spectral_axis.SpectralAxis
                                ) -> sp.Spectrum1D:
    """
    Interpolate spectrum to new spectral axis.


    Parameters
    ----------
    spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Spectrum to interpolate to new spectral axis
    new_spectral_axis : sp.Spectrum1D.spectral_axis 
        Spectral axis to intepolate the spectrum to

    Returns
    -------
    new_spectrum : sp.Spectrum1D
        New spectrum interpolated to given spectral_axis
    """
    # Don't run when the spectrum already has the desired spectral axis.
    if len(spectrum.spectral_axis) == len(new_spectral_axis):
        if np.array_equal(spectrum.spectral_axis, new_spectral_axis):
            logger.debug(
                'Skipping interpolation as the desired spectral axis is the same as of the spectrum.')
            return spectrum

    # Factor to scale uncertainty with difference in number of pixels
    scaling_uncertainty = len(new_spectral_axis) / len(spectrum.spectral_axis)

    # Combine the mask arrays of flux and errors
    mask_flux = ~np.isfinite(spectrum.flux)
    mask_err = ~np.isfinite(spectrum.uncertainty.array)
    mask = np.logical_or(mask_flux, mask_err)

    flux_interpolate = sci.interpolate.CubicSpline(
        spectrum.spectral_axis[~mask],
        spectrum.flux[~mask],
        extrapolate=False
    )
    # Error is interpolated as square, then taken a square-root from it
    error_interpolate = sci.interpolate.CubicSpline(
        spectrum.spectral_axis[~mask],
        spectrum.uncertainty.array[~mask]**2,
        extrapolate=False
    )

    # Interpolate on the old wave_grid
    new_flux = flux_interpolate(new_spectral_axis)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Interpolate on the old wave_grid
        new_uncertainty = np.sqrt(error_interpolate(new_spectral_axis))

    mask = _compare_masks(spectrum.spectral_axis, mask, new_spectral_axis)

    # Masking values that were NaN
    new_flux[mask] = np.nan
    new_uncertainty[mask] = np.nan
    new_uncertainty = astropy.nddata.StdDevUncertainty(
        new_uncertainty * scaling_uncertainty)

    new_spectrum = sp.Spectrum1D(
        spectral_axis=new_spectral_axis,
        flux=new_flux * spectrum.flux.unit,
        uncertainty=new_uncertainty,
        meta=spectrum.meta.copy() if spectrum.meta else {},
        mask=mask,
    )
    return new_spectrum


@interpolate2commonframe.register(sp.SpectrumCollection)
def _interpolate2commonframe_2D(spectrum: sp.SpectrumCollection,
                                new_spectral_axis: sp.spectra.spectral_axis.SpectralAxis
                                ) -> sp.SpectrumCollection:
    """
    Interpolate spectrum to new spectral axis.

    Parameters
    ----------
    spectrum : sp.SpectrumCollection
        Spectrum to interpolate to new spectral axis
    new_spectral_axis : sp.Spectrum1D.spectral_axis 
        Spectral axis to intepolate the spectrum to

    Returns
    -------
    new_spectrum : sp.SpectrumCollection
        New spectrum interpolated to given spectral_axis
    """
    raise NotImplementedError('To be added')

def _compare_masks(spectral_axis: sp.SpectralAxis,
                   mask: np.ndarray,
                   new_spectral_axis: sp.SpectralAxis) -> np.ndarray:
    """
    Utility function to create new mask for new spectral axis. This is necessary when interpolating on spectral axis of different length.

    Parameters
    ----------
    spectral_axis : sp.SpectralAxis
        Original spectral axis
    mask : np.ndarray
        Original mask for given spectral_axis
    new_spectral_axis : sp.SpectralAxis
        New spectral axis on which we interpolate.

    Returns
    -------
    new_mask : np.ndarray
        New mask as reshaped from input.
    """
    new_spectral_axis = sp.SpectralAxis(new_spectral_axis)
    new_mask = np.zeros_like(new_spectral_axis.value, dtype=bool)

    for masked_pixel in spectral_axis[mask]:
        ind = 0
        while True:
            if masked_pixel < new_spectral_axis[0] and ind == 0:
                new_mask[0] = True
                break
            if masked_pixel < new_spectral_axis[ind]:
                ind += 1
            else:
                new_mask[ind] = True
                break

    return new_mask
# %% binning_list
@progress_tracker
@skip_function
def binning_list(spectrum_list: sp.SpectrumList,
                 force_multiprocessing: bool = False,
                 force_skip: bool = False,
                 new_spectral_axis: None | sp.spectra.spectral_axis.SpectralAxis = None) -> sp.SpectrumList:
    """
    Bins the spectrum list to a common wavelength grid.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list for which to interpolate to common wavelength grid.
    force_multiprocessing : bool, optional
        Multiprocessing of the function, by default True
    force_skip : bool, optional
        If true, will skip the function completely, by default False
    new_spectral_axis : None | sp.spectra.spectral_axis.SpectralAxis
        If defined, will interpolate to this wavelength grid. Otherwise, it will interpolate to the wavelength grid of the first spectrum. By default None.

    Returns
    -------
    new_spectrum_list : sp.SpectrumList
        New spectrum list that is interpolated to a common wavelength grid

    Raises
    ------
    NotImplementedError
        The multiprocessing is currently not implemented
    """

    new_spectrum_list = sp.SpectrumList()
    if new_spectral_axis is None:
        new_spectral_axis = spectrum_list[0].spectral_axis

    if force_multiprocessing:
        logger.warning(
            'Starting multiprocessing - interpolation to common grid')
        with Pool() as p:
            new_spectrum_list = p.starmap(interpolate2commonframe,
                                          zip(spectrum_list, repeat(
                                              new_spectral_axis))
                                          )
        logger.warning('Finished multiprocessing')
    else:
        for spectrum in spectrum_list:
            new_spectrum_list.append(
                interpolate2commonframe(spectrum,
                                        new_spectral_axis=new_spectral_axis)
            )

    return new_spectrum_list


def median_subtract(spectrum_list: sp.SpectrumList):

    if type(spectrum_list[0]) == sp.Spectrum1D:
        median_spectrum = sp.Spectrum1D(
            spectral_axis=spectrum_list[0].spectral_axis,
            flux=np.nanmedian(np.asarray(
                [spectrum.flux for spectrum in spectrum_list]), axis=0) * u.dimensionless_unscaled
        )

    elif type(spectrum_list[0]) == sp.SpectrumCollection:
        raise NotImplementedError('To be added')

    new_spectrum_list = sp.SpectrumList()
    for spectrum in spectrum_list:
        new_spectrum_list.append(
            spectrum.subtract(median_spectrum, handle_meta='first_found').add(
                1*u.dimensionless_unscaled, handle_meta='first_found')
        )
    return new_spectrum_list


@time_function
def filter_median_absolute_deviation(spectrum_list: sp.SpectrumList,
                                     number_of_sigma: float = 5,
                                     window_size: int = 40,
                                     ):
    import polars as pl
    from copy import deepcopy

    flux = np.asarray([spectrum.flux.value for spectrum in spectrum_list])
    median_flux = np.nanmedian(flux, axis=0)
    absolute_deviations = abs(flux - median_flux)
    flattened = pl.Series(absolute_deviations.T.flatten()).fill_nan(None)

    # As Series objects are only 1D objects, the flux has been reshaped properly
    output = flattened.rolling_median(window_size=window_size * len(spectrum_list),
                                      center=True,
                                      min_periods=1
                                      ).gather_every(
                                          len(spectrum_list)
    ) * number_of_sigma

    new_spectrum_list = sp.SpectrumList()
    spectrum_list = deepcopy(spectrum_list)
    for spectrum in spectrum_list:
        if type(spectrum) == sp.Spectrum1D:
            indices = spectrum.uncertainty.array > output.to_numpy()
            new_flux = spectrum.flux
            new_flux[indices] = np.nan
            new_uncertainty = spectrum.uncertainty.array
            new_uncertainty[indices] = np.nan

            new_spectrum_list.append(
                sp.Spectrum1D(
                    spectral_axis=spectrum.spectral_axis,
                    flux=new_flux,
                    uncertainty=astropy.nddata.StdDevUncertainty(
                        new_uncertainty),
                    meta=spectrum.meta,
                    mask=np.isnan(new_flux)
                )
            )
    return new_spectrum_list

# %%


def normalize_spectrum(spectrum: sp.Spectrum1D | sp.SpectrumCollection,
                       quantile: float = .85,
                       polyfit: None | int = None,
                       window_size: int = 7500) -> sp.Spectrum1D | sp.SpectrumCollection:
    """
    Normalize a spectrum by either a quantile or polynomial fit.

    By default, quantile of 85% is used on window size of 7500 pixels

    Parameters
    ----------
    spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Spectrum to normalize.
    quantile : float, optional
        Quantile to use as normalization factor, by default .85
    polyfit : None | int, optional
        Polynomial fit order to use, by default None. If None, quantile in window size is used instead.
    window_size : int, optional
        Window size for quantile normalization, by default 7500 pixels.

    Returns
    -------
    normalized_spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Normalized spectrum
    """
    match polyfit:
        case None:
            normalized_spectrum = _normalize_spectrum_quantile(spectrum=spectrum,
                                                               quantile=quantile,
                                                               window_size=window_size)
        case polynomial_order if isinstance(polyfit, int):
            normalized_spectrum = _normalize_spectrum_polyfit(spectrum=spectrum,
                                                              polynomial_order=polyfit)
    return normalized_spectrum


def _normalize_spectrum_polyfit(spectrum,
                                polynomial_order: int) -> sp.Spectrum1D | sp.SpectrumCollection:
    raise NotImplementedError('To be added')


def _normalize_spectrum_quantile(spectrum: sp.Spectrum1D | sp.SpectrumCollection,
                                 quantile: float = .85,
                                 window_size: int = 7500) -> sp.Spectrum1D | sp.SpectrumCollection:
    """
    Normalize spectrum by a quantile in a rolling window of a given size.

    Parameters
    ----------
    spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Spectrum to normalize.
    quantile : float, optional
        Quantile by which to normalize, by default .85. Value of .5 is for median normalization.
    window_size : int, optional
        Window size for the rolling window, by default 7500 pixels.

    Returns
    -------
    normalized_spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Normalized spectrum.

    Raises
    ------
    NotImplementedError
        Spectral Collections are not implemented yet.
    """
    if type(spectrum) == sp.SpectrumCollection:
        raise NotImplementedError
    
    if spectrum.uncertainty is None:
        raise ValueError('The uncertainty is not defined.')
    
    old_flux = astropy.nddata.NDDataArray(data=spectrum.flux.value * u.dimensionless_unscaled,
                                          uncertainty=astropy.nddata.StdDevUncertainty(spectrum.uncertainty.array))

    # Dealing with endianness of arrays for pandas
    new_array = np.asarray(spectrum.flux.value)
    if new_array.dtype.byteorder != '=':
        new_array = new_array.byteswap().view(new_array.dtype.newbyteorder('='))


    normalization_function = pd.Series(new_array).rolling(window_size,
                                                          min_periods=1,
                                                          center=True).quantile(
        quantile
    )

    normalization_function = astropy.nddata.NDDataArray(
        data=normalization_function)

    match type(spectrum):
        case sp.Spectrum1D:
            new_spectrum = sp.Spectrum1D(
                spectral_axis=spectrum.spectral_axis,
                flux=old_flux.divide(
                    normalization_function).data * u.dimensionless_unscaled,
                # The numpy thing is weird, why does this work like this?
                uncertainty=astropy.nddata.StdDevUncertainty(old_flux.divide(
                    normalization_function).uncertainty.array.to_numpy()),
                mask=spectrum.mask if spectrum.mask is not None else None,
                meta=spectrum.meta if spectrum.meta is not None else {},
            )
        case sp.SpectrumCollection:
            raise NotImplementedError('Spectral collection are not used.')

    new_spectrum.meta['normalization'] = True # type: ignore
    return new_spectrum

# %% normalize_list
@progress_tracker
@save_and_load
def normalize_list(spectrum_list: sp.SpectrumList,
                   quantile: float = .85,
                   polyfit_order: int | None = None,
                   force_multiprocessing: bool = False,
                   force_load: bool = False,
                   force_skip: bool = False) -> sp.SpectrumList:
    """
    Normalize a spectrum list

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list to normalize.
    quantile : float, optional
        Quantile to which to normalize with rolling window, by default .85
    linfit : bool, optional
        If true, will do a linear fit instead, by default False
    force_multiprocessing : bool, optional
        If true, will run this function through multiprocessing, by default True
    force_load : bool, optional
        Whether to force loading of result (True), instead of calculation (False), by default False
    force_skip : bool, optional
        Whether to skip running the function completely (True), or run normally (False),, by default False

    Returns
    -------
    new_spectrum_list : sp.SpectrumList
        New spectrum list that has been normalized.
    """
    # For looping through list via multiprocesses

    if force_multiprocessing:
        # raise NotImplementedError
        logger.warning('Starting multiprocessing - normalization')
        with Pool() as p:
            # Throws bunch of warning on weakref, but seems to work. WTF?
            new_spectrum_list = p.starmap(normalize_spectrum,
                                          zip(spectrum_list, repeat(
                                              quantile), repeat(polyfit_order))
                                          )
        logger.warning('Finished multiprocessing')

    else:
        new_spectrum_list = sp.SpectrumList()
        for spectrum in spectrum_list:
            new_spectrum_list.append(
                normalize_spectrum(spectrum=spectrum,
                                   quantile=quantile,
                                   polyfit=polyfit_order)
            )

    return new_spectrum_list


# %% replace_flux_units_transmission
@save_and_load
def replace_flux_units(spectra: sp.SpectrumList | sp.Spectrum1D | sp.SpectrumCollection,
                       unit: u.Unit,
                       force_load: bool = False,
                       force_skip: bool = False,
                       pkl_name: str = '') -> sp.SpectrumList | sp.Spectrum1D | sp.SpectrumCollection:
    """
    Replaces flux unit to specified one.

    This function does not modify the flux or uncertainty, unlike sp.Spectru1D.with_flux_unit(). Its purpose is to add unit after it has been lost.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList | sp.Spectrum1D | sp.SpectrumCollection
        Spectrum list to add unit to
    unit : u.Unit
        Unit to add to 
    force_load : bool, optional
        Whether to force loading of result (True), instead of calculation (False), by default False
    force_skip : bool, optional
        Whether to skip running the function completely (True), or run normally (False), by default False
    pkl_name : str, optional
        Pickle name to use, by default ''.

    Returns
    -------
    sp.SpectrumList | sp.Spectrum1D | sp.SpectrumCollection
        Spectra with replaced unit.
    """

    if type(spectra) == sp.SpectrumList:
        new_spec_list = sp.SpectrumList()
        for spectrum in spectra:
            new_spectrum = sp.Spectrum1D(
                spectral_axis=spectrum.spectral_axis,
                flux=spectrum.flux.value * unit,
                uncertainty=astropy.nddata.StdDevUncertainty(
                    spectrum.uncertainty.array),
                mask=spectrum.mask,
                meta=spectrum.meta,
            )
            new_spec_list.append(new_spectrum)
        return new_spec_list

    elif type(spectra) == sp.Spectrum1D:
        new_spectrum = sp.Spectrum1D(
            spectral_axis=spectra.spectral_axis,
            flux=spectra.flux.value * unit,
            uncertainty=astropy.nddata.StdDevUncertainty(
                spectra.uncertainty.array),
            mask=spectra.mask,
            meta=spectra.meta,
        )
        return new_spectrum
    elif type(spectra) == sp.SpectrumCollection:
        raise NotImplementedError('Spectrum Collections are not yet supported')
    else:
        raise TypeError('Spectrum type is wrong')
# %% cosmic_correction

@time_function
@progress_tracker
@save_and_load
def cosmic_correction_all(spec_list, force_load=False, force_skip=False) -> sp.SpectrumList:
    """
    Correction for cosmic for each night separately, using entire spectra list

    Parameters
    ----------
    spec_list : sp.SpectrumList
        Spectra to correct.

    Returns
    -------
    new_spec_list : sp.SpectrumList
        Corrected spectra.

    """
    num_nights = spec_list[-1].meta['Night_num']
    new_spec_list = sp.SpectrumList()
    for ni in range(num_nights):
        # Getting night data
        sublist = get_sublist(spec_list, 'Night_num', ni+1)
        # Calculating master_night
        cosmic_corrected = smcalc._cosmic_correction_night(sublist)
        # Appending master_night
        new_spec_list.append(cosmic_corrected)
    new_spec_list = sum(new_spec_list, [])
    return new_spec_list

#%% PCA correction
## vaulato

from sklearn.decomposition import PCA

def apply_pca(spectrum_list: sp.SpectrumList,
              ncomps: int,
              force_load: bool = False,
              force_skip: bool = False,
              pkl_name: str = 'PCA_corrected.pkl'
              ) -> sp.SpectrumList:
    """
    Apply PCA to a list of spectra, subtract PCA components, return corrected spectra.
    """
    print('---------------------------------------------------')
    print("Number of principal components currently used = ", ncomps)
    print('---------------------------------------------------')
    
    if len(spectrum_list) == 0:
        raise ValueError("Input spectrum list is empty.")

    n_spectra = len(spectrum_list)
    n_wave = len(spectrum_list[0].flux.value)

    matrix = np.zeros((n_spectra, n_wave))

    for i, s in enumerate(spectrum_list):
        flux = s.flux.value
        if len(flux) != n_wave:
            raise ValueError(f"Spectrum {i} has inconsistent shape.")
        matrix[i, :] = flux

    # Remove spectra that are entirely NaN
    valid_rows = ~np.all(np.isnan(matrix), axis=1)
    if not np.any(valid_rows):
        raise ValueError("All spectra are completely NaN — nothing to do.")

    matrix = matrix[valid_rows, :]
    valid_spectra = [spectrum_list[i] for i, valid in enumerate(valid_rows) if valid]

    # Detect columns (wavelength bins) that are fully NaN
    col_nan = np.all(np.isnan(matrix), axis=0)
    if np.any(col_nan):
        print(f"Dropping {np.sum(col_nan)} wavelength bins with all NaNs.")
        print('---------------------------------------------------')
        matrix = matrix[:, ~col_nan]

    # Fill remaining NaNs in partially missing columns
    col_mean = np.nanmean(matrix, axis=0)
    inds = np.where(np.isnan(matrix))
    matrix[inds] = np.take(col_mean, inds[1])

    # Center data
    matrix -= np.mean(matrix, axis=0)

    # PCA
    pca = PCA(n_components=ncomps)
    pcs = pca.fit_transform(matrix)
    components = pca.components_

    # Rebuild PCA contribution
    reconstructed = np.dot(pcs, components) + pca.mean_

    # Subtract PCA from original matrix
    corrected_matrix = matrix - reconstructed 

    # Write corrected fluxes back to valid_spectra
    full_wave_mask = ~col_nan
    from specutils import Spectrum1D

    corrected_spectra = []

    for i, s in enumerate(valid_spectra):
        corrected_flux = np.full_like(s.flux.value, np.nan)
        corrected_flux[full_wave_mask] = corrected_matrix[i, :]
        corrected_spectrum = sp.Spectrum1D(
            flux=corrected_flux * u.Unit(s.flux.unit),#s.flux.unit,
            spectral_axis=s.spectral_axis,
            uncertainty=astropy.nddata.StdDevUncertainty(s.uncertainty.array),
            meta = s.meta
    )
        corrected_spectra.append(corrected_spectrum)
        

    return corrected_spectra

@save_and_load
def apply_pca_all(
    spec_list: sp.SpectrumList,
    ncomps: int,
    force_load: bool = False,
    force_skip: bool = False,
    pkl_name: str = 'PCA_corrected.pkl'
    ) -> sp.SpectrumList:
    """
    Apply PCA correction to spectra, treating each night separately.

    Parameters
    ----------
    spec_list : sp.SpectrumList
        Input spectra list (with 'Night_num' in meta).

    Returns
    -------
    corrected_spec_list : sp.SpectrumList
        PCA-corrected spectra, combined over all nights.
    """
    # Determine number of nights
    num_nights = spec_list[-1].meta['Night_num']
    corrected_spec_list = sp.SpectrumList()

    for ni in range(num_nights):
        print(f"\n=== Processing Night {ni+1} ===")
        # Select spectra for this night
        sublist = get_sublist(spec_list, 'Night_num', ni+1)

        # Apply PCA on this night's spectra
        corrected_sublist = apply_pca(
            sublist,
            ncomps=ncomps,
            force_load=force_load,
            force_skip=force_skip,
            pkl_name=pkl_name.replace(".pkl", f"_night{ni+1}.pkl")
        )

        # Append results
        corrected_spec_list.extend(corrected_sublist)

    # Sort or preserve order if needed
    return corrected_spec_list


#%% Masking telluric emission OH lines 
## vaulato

from astropy.table import Table
# speed of light in km/s
cLight_km = 299792.458

def build_OH_spectral_regions(
    linelist_path: str = '',
    mask_width_const: float = 0.2, # default mask_width_const
    mask_width_mult: float = 0.01, # default mask_width_mult
    line_strength_cutoff=0.0,
    RV_shift=0
    ) -> sp.SpectrumList:
    """
    Build a list of SpectralRegion objects masking OH lines.
    
    Parameters
    ----------
    linelist_path : str
        Full path to the OH line list CSV file.
    mask_width_const : float
        Constant width to mask around each line center [Å].
    mask_width_mult : float
        Additional width proportional to sqrt(strength).
    line_strength_cutoff : float
        Fraction of maximum strength to consider lines.
    RV_shift : float
        Radial velocity shift in km/s.
    
    Returns
    -------
    list of SpectralRegion
        List of regions to mask.
    """
    oh_table = Table.read(linelist_path)
    wave1 = np.array(oh_table['lambda1']) #/ 1e4  # Angstrom -> micron
    wave2 = np.array(oh_table['lambda2']) #/ 1e4
    strength = np.array(oh_table['Flux'])
    
    if RV_shift:
        factor = 1.0 + RV_shift / cLight_km
        wave1 *= factor
        wave2 *= factor

    keep = np.where(strength / strength.max() > line_strength_cutoff)[0]

    regions = []
    for i in keep:
        for w in (wave1[i], wave2[i]):
            half_width = mask_width_const + np.sqrt(strength[i]) * mask_width_mult
            center = w * u.AA
            width = half_width * u.AA
            region = sp.SpectralRegion(center - width, center + width)
            regions.append(region)
    return regions


def mask_OH_lines_in_spectrum_list(
        spectrum_list: sp.SpectrumList,
        linelist_path: str = '',
        mask_width_const: float = 0.2, # default mask_width_const
        mask_width_mult: float = 0.001, # default mask_width_mult
        line_strength_cutoff=0.0,
        RV_shift=0,
        pkl_name: str = 'OH_lines_masked.pkl'
        ) -> sp.SpectrumList:
    """
    Mask OH lines in a SpectrumList using a tabulated linelist.
    
    Parameters
    ----------
    spec_list : SpectrumList
        Input list of spectra to mask.
    linelist_path : str
        Path to the OH linelist CSV.
    mask_width_const, mask_width_mult, line_strength_cutoff, RV_shift
        Passed through to build_OH_spectral_regions.
    
    Returns
    -------
    SpectrumList
        New list of spectra with OH regions masked.
    """
    regions = build_OH_spectral_regions(
        linelist_path,
        mask_width_const,
        mask_width_mult,
        line_strength_cutoff,
        RV_shift
        )
    
    OH_masked_spec_list = sp.SpectrumList()
    
    for spec in spectrum_list:
        # excise each region sequentially
        masked_spec = spec
        
        for region in regions:
            masked_spec = exciser_fill_with_nan(masked_spec, region)
        
        OH_masked_spec_list.append(masked_spec)
    
    return OH_masked_spec_list


# %% calculate_master_list
@progress_tracker
@save_and_load
def calculate_master_list(spectrum_list: sp.SpectrumList,
                          key: None | str = None,
                          value: None | str | bool = None,
                          sn_type: None | str = None,
                          method: str = 'average',
                          force_load: bool = False,
                          force_skip: bool = False,
                          pkl_name: str = ''
                          ) -> sp.SpectrumList:
    """
    Calculates list of masters for the full dataset. The type of master is defined by key, value, sn_type and method used. Ea

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list including the full dataset for which to calculate masters
    key : None | str, optional
        Key which is used to define type of master, by default None
    value : None | str, optional
        Value which is used for filtering the spectrum_list, by default None
    sn_type : None | str, optional
        Type of weighting, by default None. Check rats.spectra_manipulation_subroutines.calculation._gain_weights() for more details.
    method : str, optional
        Method which to use to generate the master, by default 'average'
    force_load : bool, optional
        Force loading the result of this function, instead of recalculating it, by default False
    force_skip : bool, optional
        Force skipping this funciton, by default False
    pkl_name : str, optional
        Name of the pickle_file where to save the output, by default ''

    Returns
    -------
    master_list : sp.SpectrumList
        List of master spectra made for each night [ind == 1...n] and nights combined [ind == 0].
    """

    # FIXME Should have a division on different instruments
    # TODO: The master_all spectrum could have multiple spectra inside the spectrum1D/ spectrumCollection to include different instruments.
    # CLEANME
    # Warning for non-normalized spectra
    if (spectrum_list[0].meta['normalization'] == False) & (key is not None):
        logger.warning('The spectra are not normalized.')
        logger.warning('    The master list will still be calculated.')

    # Getting the right sublist based on type of master
    if key is None:
        sublist = sp.SpectrumList(spectrum_list.copy())
    else:
        sublist = get_sublist(spectrum_list, key, value)
        spectrum_list = sublist

    assert (len(spectrum_list) !=
            0), 'The spectrum list is empty. Cannot calculate the master.'

    spectrum_type = smcalc._get_spectrum_type(key=key,
                                              value=value)
    smcalc._check_night_ordering(spectrum_list)

    number_of_nights = sublist[-1].meta['Night_num']

    # Master of nights combined
    master_list = sp.SpectrumList()
    master_all = smcalc._calculate_master(sublist,
                                          spectrum_type=spectrum_type,
                                          night='nights-combined',
                                          num_night='"combined"',
                                          rf=sublist[0].meta['RF'],
                                          sn_type=sn_type,
                                          method=method)
    master_list.append(master_all)

    for ni in range(number_of_nights):
        # Getting night data
        sublist = get_sublist(spectrum_list, 'Night_num', ni+1)
        if len(sublist) == 0:
            logger.warning(
                f'No spectra were found for given key/value selection for night {ni}. This night will be skipped and the resulting master list will not have a spectrum for this night.')
            continue

        master_night = smcalc._calculate_master(
            spectrum_list=sublist,
            spectrum_type=spectrum_type,
            night=sublist[0].meta['Night'],
            num_night=str(ni+1),
            rf=sublist[0].meta['RF'],
            sn_type=sn_type,
            method=method
        )
        master_list.append(master_night)

    return master_list

# %% wiggle correction


def wiggle_correction(spectrum_list: sp.SpectrumList,
                      binning_factor: int = 200) -> sp.SpectrumList:
    """
    Correction for wiggles in spectrum list by fitting a cubic spline to the spectrum with a given binning factor.

    The cubic spline is calculated for overbinned spectrum by binning factor.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list to correct for wiggles
    binning_factor : int, optional
        Binning factor for overbinned spectrum, by default 200.

    Returns
    -------
    new_spectrum_list : sp.SpectrumList
        Spectrum list corrected for wiggles
    """

    new_spectrum_list = sp.SpectrumList()

    for ind, item in enumerate(spectrum_list):
        logger.info(
            f'Correcting for wiggles and renormalizing for spectrum {ind}/{len(spectrum_list)}')

        x, y, yerr = binning_spectrum(item, 200, as_spectrum= False)

        ind_mask_int = np.isfinite(y)  # type: ignore
        cs = CubicSpline(x[ind_mask_int], y[ind_mask_int], extrapolate=False)

        interpolated_spectrum = sp.Spectrum1D(
            spectral_axis=item.spectral_axis,
            flux=(cs(item.spectral_axis.value))*u.dimensionless_unscaled,
        )

        new_spectrum = item.divide(interpolated_spectrum,
                                   handle_meta='first_found'
                                   )
        new_spectrum_list.append(new_spectrum)
    return new_spectrum_list


# %% spec_list_master_correct
@progress_tracker
@save_and_load
def master_out_correction(spectrum_list: sp.SpectrumList,
                          master_list: sp.SpectrumList,
                          unit: u.Unit | None = None,
                          force_load: bool = False,
                          force_skip: bool = False,
                          pkl_name: str = ''
                          ) -> sp.SpectrumList:
    """
    Correct spectrum list for master out.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list to correct data for.
    master_list : sp.SpectrumList
        Master list to correct data with. Must be ordered such that 'Night_num' keyword is the night respective indice.
    unit : u.Unit | None, optional
        Unit to add to the corrected spectrum, by default None. If None, no unit is added. Normally the F_lam unit is correct, which corresponds to the differential unit gained by dividing normalized spectrum with its master out. Adding unit provides further functionality to the transmission spectrum, allowing different representation (such as atmospheric scale height).
    force_load : bool, optional
        Whether to force loading the output, by default False. If true, a pkl_name file is going to be looked for, and if found, the output is going to be loaded.
    force_skip : bool, optional
        Force skipping of the function, by default False. If true, the function is skipped completely. This means NO output is being given.
    pkl_name : str, optional
        Pickle name for the save data, by default ''. 

    Returns
    -------
    corrected_list : sp.SpectrumList
        Master out corrected spectrum list.
    """
    corrected_list = sp.SpectrumList()

    for item in spectrum_list:
        num_night = item.meta['Night_num']
        master_night = master_list[num_night]
        divided_spectrum = item.divide(master_night, handle_meta='first_found')

        corrected_list.append(divided_spectrum)
    if unit is not None:
        corrected_list = replace_flux_units(corrected_list, unit)
        if isinstance(corrected_list, sp.Spectrum1D) or isinstance(corrected_list, sp.SpectrumCollection):
            corrected_list = sp.SpectrumList([corrected_list])

    return corrected_list
# %%


@progress_tracker
@time_function
def master_out_correction_StarRotator(spectrum_list: sp.SpectrumList,
                                      RM_model: StarRotator,
                                      master_out: sp.SpectrumList,
                                      ) -> sp.SpectrumList:
    """
    Correct for master out including residuals as calculated by StarRotator

    This function corrects for RM+CLV effect.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list to correct master out for
    RM_model : StarRotator
        RM_model as given out by StarRotator
    master_out : sp.SpectrumList
        Master out list to use as base out-of-transit spectrum

    Returns
    -------
    corrected_list : sp.SpectrumList
        Corrected spectrum list
    """

    assert len(RM_model.spectra) == len(
        spectrum_list), 'RM model from StarRotator does not have same length as spectra'
    assert (RM_model.times == np.asarray([item.meta['Phase'].data for item in spectrum_list])).all(
    ), 'The phase array of RM model and spectrum list is not the same'

    corrected_list = sp.SpectrumList()

    if RM_model.residual is None or RM_model.lightcurve is None:
        raise ValueError("RM_model.residual and RM_model.lightcurve must not be None")
    for spectrum, RM_master, delta in zip(spectrum_list, RM_model.residual, RM_model.lightcurve):
        master_night = master_out[spectrum.meta['Night_num']]

        RM_residuals = sp.Spectrum1D(
            spectral_axis=RM_model.wl * 10 * u.AA, # type: ignore
            flux=RM_master/delta * u.dimensionless_unscaled,
            uncertainty=astropy.nddata.StdDevUncertainty(
                np.zeros_like(RM_master))
        )

        RM_residuals = interpolate2commonframe(RM_residuals,
                                               spectrum.spectral_axis)
        master_night.divide(RM_residuals)

        divided_spectrum = spectrum.divide(
            master_night, handle_meta='first_found')

        corrected_list.append(divided_spectrum)
    return corrected_list


# %% exciser_fill_with_nan
def exciser_fill_with_nan(spectrum, region):
    """
    Takes a spectrum and fills given region with NaNs
    Input:
        spectrum ; sp.Spectrum1D - spectrum to mask
        region ; sp.SpectralRegion - region to mask
    Output:
        new_spectrum ; sp.Spectrum1D - masked spectrum

    """
    spectral_axis = spectrum.spectral_axis
    excise_indices = None

    for subregion in region:
        # Find the indices of the spectral_axis array corresponding to the subregion
        region_mask = (spectral_axis >= region.lower) & (
            spectral_axis < region.upper)
        region_mask = (spectral_axis >= subregion.lower) & (
            spectral_axis < subregion.upper)
        temp_indices = np.nonzero(region_mask)[0]
        if excise_indices is None:
            excise_indices = temp_indices
        else:
            excise_indices = np.hstack((excise_indices, temp_indices))

    new_spectral_axis = spectrum.spectral_axis.copy()
    new_flux = spectrum.flux.copy()
    modified_flux = new_flux.value
    modified_flux[excise_indices] = np.nan
    if spectrum.mask is not None:

        new_mask = spectrum.mask
        new_mask[excise_indices] = True
    else:
        new_mask = None
    if spectrum.uncertainty is not None:

        new_uncertainty = spectrum.uncertainty
        # new_uncertainty[excise_indices] = np.nan
    else:
        new_uncertainty = None

    # Return a new object with the regions excised.
    return sp.Spectrum1D(flux=modified_flux * new_flux.unit,
                         spectral_axis=new_spectral_axis,
                         uncertainty=new_uncertainty,
                         mask=new_mask,
                         meta=spectrum.meta.copy(),
                         wcs=spectrum.wcs,
                         velocity_convention=spectrum.velocity_convention)

# %% spec_list_mask_region


def spec_list_mask_region(spec_list, sr):
    """
    Mask region with NaNs in a spectrum list
    Input:
        spec_list ; sp.SpectrumList to mask
        sr ; sp.SpectralRegion which values to mask
    Output:
        new_spec_list ; sp.SpectrumList masked spectrum list
    """
    new_spec_list = sp.SpectrumList()
    for ii, spec in enumerate(spec_list):
        item = exciser_fill_with_nan(spec, sr)
        new_spec_list.append(item)
    return new_spec_list

# %% extract_velocity_field
def extract_velocity_field(spectrum: sp.Spectrum1D,
                           shift_BERV: float,
                           shift_v_sys: float,
                           shift_v_star: float,
                           shift_v_planet: float,
                           shift_constant: u.Quantity = 0*u.km/u.s,#type: ignore
                           ) -> list[u.Quantity]:
    """
    Extracts velocity field for the shift.

    Parameters
    ----------
    spectrum : sp.Spectrum1D
        Spectrum from which to extract velocities.
    shift_BERV : float
        1/0/-1, otherwise the velocity is scaled.
    shift_v_sys : float
        1/0/-1, otherwise the velocity is scaled.
    shift_v_star : float
        1/0/-1, otherwise the velocity is scaled.
    shift_v_planet : float
        1/0/-1, otherwise the velocity is scaled.
    shift_constant : u.Quantity, optional
        Constant velocity shift, by default 0*u.km/u.s.

    Returns
    -------
    list[u.Quantity]
        List of velocities to shift by.
    """
    velocity_field = []
    
    if spectrum.meta is None:
        raise ValueError('The spectrum does not have meta data.')
    
    if shift_BERV != 0:
        velocity_field.append(
            spectrum.meta['velocity_BERV'].data * spectrum.meta['velocity_BERV'].unit * shift_BERV)
    if shift_v_sys != 0:
        velocity_field.append(
            spectrum.meta['velocity_system'].data * spectrum.meta['velocity_system'].unit * shift_v_sys)
    if shift_v_star != 0:
        velocity_field.append(
            spectrum.meta['velocity_star'].data * spectrum.meta['velocity_star'].unit * shift_v_star)
    if shift_v_planet != 0:
        velocity_field.append(
            spectrum.meta['velocity_planet'].data * spectrum.meta['velocity_planet'].unit * shift_v_planet)
    if shift_constant != 0:
        velocity_field.append(shift_constant)
    return velocity_field
# %% shift_spectrum_multiprocessing
def shift_spectrum_multiprocessing(spectrum,
                                   shift_BERV,
                                   shift_v_sys,
                                   shift_v_star,
                                   shift_v_planet,
                                   shift_constant):
    """
    Convenience function to pass to multiprocessing.

    Parameters
    ----------
    spectrum : sp.Spectrum1D
        Spectrum to shift.
    shift_BERV : float
        Whether to shift spectrum by BERV. If 1, will shift by BERV keyword inside each spectrum. If -1, will shift by -BERV. If 0, will not shift by BERV at all. Other floats are also possible, though the usage is not meaningful.
    shift_v_sys : float
        Whether to shift spectrum by systemic velocity. If 1, will shift by v_sys keyword inside each spectrum. If -1, will shift by -v_sys. If 0, will not shift by v_sys at all. Other floats are also possible, though the usage is not meaningful.
    shift_v_star : float
        Whether to shift by stellar velocity. If 1, will shift by v_star keyword inside each spectrum. If -1, will shift by -v_star. If 0, will not shift by v_star at all. Other floats are also possible, though the usage is not meaningful.
    shift_v_planet : float
        Whether to shift by planet velocity. If 1, will shift by v_planet keyword inside each spectrum. If -1, will shift by -v_planet. If 0, will not shift by v_planet at all. Other floats are also possible, though the usage is not meaningful.
    shift_constant : float
        Shift by arbitrary constant velocity.

    Returns
    -------
    sp.Spectrum1D
        Shifted spectrum.
    """
    velocity_field = extract_velocity_field(spectrum,
                                            shift_BERV=shift_BERV,
                                            shift_v_sys=shift_v_sys,
                                            shift_v_star=shift_v_star,
                                            shift_v_planet=shift_v_planet,
                                            shift_constant=shift_constant,
                                            )
    new_spectrum = _shift_spectrum(spectrum, velocity_field)
    return new_spectrum


# %% shift_list
@time_function
@progress_tracker
@save_and_load
def shift_list(spectrum_list: sp.SpectrumList,
               shift_BERV: float,
               shift_v_sys: float,
               shift_v_star: float,
               shift_v_planet: float,
               shift_constant: u.Quantity = 0 *u.km/u.s, #type: ignore
               shift_key: str | None = None,
               force_multiprocessing: bool = False,
               force_load=False,
               force_skip=False,
               pkl_name='',
               ) -> sp.SpectrumList:
    """
    Shift spectrum list to different rest frame.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list which to shift.
    shift_BERV : float
        Whether to shift spectrum by BERV? If 1, will shift by BERV keyword inside each spectrum. If -1, will shift by -BERV. If 0, will not shift by BERV at all. Other floats are also possible, though the usage is not meaningful.
    shift_v_sys : float
        Whether to shift spectrum by systemic velocity. If 1, will shift by v_sys keyword inside each spectrum. If -1, will shift by -v_sys. If 0, will not shift by v_sys at all. Other floats are also possible, though the usage is not meaningful.
    shift_v_star : float
        Whether to shift by stellar velocity. If 1, will shift by v_star keyword inside each spectrum. If -1, will shift by -v_star. If 0, will not shift by v_star at all. Other floats are also possible, though the usage is not meaningful.
    shift_v_planet : float
        Whether to shift by planet velocity. If 1, will shift by v_planet keyword inside each spectrum. If -1, will shift by -v_planet. If 0, will not shift by v_planet at all. Other floats are also possible, though the usage is not meaningful.
    shift_constant : u.Quantity, optional
        Whether to shift by a constant shift, by default 0. Must be astropy quantity with velocity units.
    shift_key : str | None, optional
        Whether to shift by custom defined velocity, by default None. If not None, will look for the key in each spectrum.meta parameter. This parameter must be defined and a astropy.units Quantity in units of velocity.
    force_multiprocessing : bool, optional
        Whether to force multiprocessing, by default True.
    force_load : bool, optional
        _description_, by default False
    force_skip : bool, optional
        _description_, by default False
    pkl_name : str, optional
        _description_, by default ''

    Returns
    -------
    _type_
        _description_

    Raises
    ------
    NotImplementedError
        _description_
    """

    if shift_key is not None:
        raise NotImplementedError
    # Deepcopying spec_list
    spectrum_list = deepcopy(spectrum_list)
    # For cycle that shifts the spectral_axis by given list of velocities
    if force_multiprocessing:
        logger.warning('Starting multiprocessing - Shifting spectrum list')
        with Pool() as p:
            new_spectrum_list = p.starmap(shift_spectrum_multiprocessing,
                                          zip(spectrum_list,
                                              repeat(shift_BERV),
                                              repeat(shift_v_sys),
                                              repeat(shift_v_star),
                                              repeat(shift_v_planet),
                                              repeat(shift_constant),
                                              #   repeat(linfit)
                                              )
                                          )
        new_spectrum_list = sp.SpectrumList(new_spectrum_list)
        logger.warning('Finished multiprocessing')
    else:
        new_spectrum_list = sp.SpectrumList()
        for ind, spectrum in enumerate(spectrum_list):
            logger.info(
                f'Shifting spectrum number: {ind+1}/{len(spectrum_list)}')

            new_spectrum_list.append(
                shift_spectrum_multiprocessing(spectrum, shift_BERV,
                                               shift_v_sys,
                                               shift_v_star,
                                               shift_v_planet,
                                               shift_constant)
            )
    return new_spectrum_list

# %% sort_spec_list


@skip_function
def sort_spectrum_list(spectrum_list: sp.SpectrumList,
                       force_skip=False) -> sp.SpectrumList:
    """
    Sorts spectrum list by BJD time located in the meta['BJD'] of each spectrum

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list to sort.
    force_skip : bool, optional
        Whether to force skipping, by default False

    Returns
    -------
    sorted_spectrum_list : sp.SpectrumList
        Sorted spectrum list.
    """
    bjd = []
    for item in spectrum_list:
        bjd.append(item.meta['BJD'].value)
    ind = np.argsort(bjd)
    sorted_spectrum_list = sp.SpectrumList()
    for new_index, spectrum_index in enumerate(ind):
        sorted_spectrum_list.append(spectrum_list[spectrum_index])

    for ind, item in enumerate(sorted_spectrum_list):
        item.meta['Spec_num'] = ind + 1

    return sorted_spectrum_list
# %% extract_average_uncertainty_from_region


def extract_average_uncertainty_from_region(spec, line_list, diff_unc=1*u.AA):#type: ignore
    """
    Extracts average uncertainty from spectral region
    Input:
        spec ; sp.Spectrum1D - spectrum from which to extract uncertainty
        line_list ; list - list of lines in format [position1*u.AA,position2*u.AA]
        diff_unc ; float - value which defines the range around the line to calculate error from
    Output:
        unc_list ; list - list of errors for each line in list
    """
    unc_list = []
    for line in line_list:
        spec_region = sp.SpectralRegion(line-diff_unc, line+diff_unc)
        unc_list.append(np.nanmean(extract_region_in_spectrum(
            spec, spec_region).uncertainty.array))
    return unc_list
# %% velocity_domain_sgl


def velocity_domain_single_line(spectrum: sp.Spectrum1D | sp.SpectrumCollection,
                                line: u.Quantity,
                                constraint: list = [-100, 100]*u.km/u.s) -> sp.Spectrum1D | sp.SpectrumCollection:#type: ignore
    """
    Converts a spectrum to velocity domain with a rest value of line using relativistic conversion.

    Parameters
    ----------
    spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Spectrum to convert the spectral axis to.
    line : u.Quantity
        Line list across which to velocity fold. Each line must be a u.Quantity.
    constraint : list, optional
        Constraints to which cut the resulting velocity spectrum, by default [-100,100]*u.km/u.s.

    Returns
    -------
    sp.Spectrum1D | sp.SpectrumCollection
        Spectrum in velocity range
    """
    if isinstance(spectrum, sp.Spectrum1D):
        velocity_spectrum = spectrum.with_spectral_axis_unit(
            u.km/u.s,#type: ignore
            velocity_convention='relativistic',
            rest_value=line
        )
    elif isinstance(spectrum, sp.SpectrumCollection):
        raise NotImplementedError("with_spectral_axis_unit is not available for SpectrumCollection")
    else:
        raise TypeError("Unsupported spectrum type")
    velocity_region_to_extract = sp.SpectralRegion(
        constraint[0],
        constraint[1]
    )

    velocity_spectrum = extract_region_in_spectrum(velocity_spectrum,
                                                   velocity_region_to_extract)
    return velocity_spectrum


def velocity_fold_single_spectrum(spectrum: sp.Spectrum1D | sp.SpectrumCollection,
                                  line_list: list[u.Quantity],
                                  constraint: list = [-100, 100]*u.km/u.s #type: ignore
                                  ) -> tuple[sp.Spectrum1D | sp.SpectrumCollection, sp.SpectrumList]:
    """
    Folds a single spectrum across velocity list, and return an average of them.

    Parameters
    ----------
    spectrum : sp.Spectrum1D | sp.SpectrumCollection
        Spectrum to velocity fold across line list.
    line_list : list[u.Quantity]
        Line list across which to velocity fold. Each line must be a u.Quantity.
    constraint : list, optional
        Constraint to cut the spectrum velocity range to, by default [-100,100]*u.km/u.s.

    Returns
    -------
    sp.Spectrum1D | sp.SpectrumCollection
        Velocity folded spectrum.
    sp.SpectrumList
        Each individual line spectrum in velocity range. The list is of the length of line_list
    """

    spectra_separate_lines = sp.SpectrumList()
    for line in line_list:
        spectra_separate_lines.append(
            velocity_domain_single_line(spectrum,
                                        line,
                                        constraint=constraint
                                       )
        )

    spectra_separate_lines = binning_list(spectra_separate_lines)

    if len(spectra_separate_lines) != 1:
        for left, right in pairwise(spectra_separate_lines):
            assert left.spectral_axis is right.spectral_axis, 'The rebinning on the same wavelength grid failed'

    velocity_spectrum = smcalc._calculate_master(spectra_separate_lines)
    return velocity_spectrum, spectra_separate_lines


# %% velocity_fold
def velocity_fold_spectrum_list(spectrum_list: sp.SpectrumList,
                                line_list: list[u.Quantity],
                                constraint: list = [-100, 100]*u.km/u.s #type: ignore
                                ) -> tuple[sp.SpectrumList, sp.SpectrumList]:
    """
    Velocity folds the spectrum list across a line list.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list to do the velocity fold on
    line_list : list[u.Quantity]
        Line list across which to velocity fold. Each line must be a u.Quantity.
    constraint : list, optional
        Constraint to which to limit the resulting spectra to, by default [-100,100]*u.km/u.s. Meaning, although the resulting velocity folded spectra are wider than constraint, only the constrained region will be returned.

    Returns
    -------
    sp.SpectrumList
        Spectrum list of velocity folded spectra with length of len(spectrum_list).
    sp.SpectrumList
        Spectrum list of each separate lines velocity folded. Shape is (len(spectrum_list), (len(line_list)))
    """
    new_spectrum_list = sp.SpectrumList()
    line_spectra_separated = sp.SpectrumList()
    for spectrum in spectrum_list:  # For cycle through all spectra
        velocity_spectrum, spectra_separate_lines = velocity_fold_single_spectrum(
            spectrum=spectrum,
            line_list=line_list,
            constraint=constraint
        )
        new_spectrum_list.append(velocity_spectrum)
        line_spectra_separated.append(spectra_separate_lines)

    return sp.SpectrumList(new_spectrum_list), sp.SpectrumList(line_spectra_separated)
# %% Injection of planetary signal
def inject_planetary_signal(spectrum_list: sp.SpectrumList,
                            template: sp.Spectrum1D,
                            offset: u.Quantity = -100*u.km/u.s #type: ignore
                            ) -> sp.SpectrumList:
    """
    Injects a planetary signal inside a spectrum list. 

    The spectrum list should be within the barycenter rest frame.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list to inject signal in
    template : sp.Spectrum1D
        Template to use as a injecting signal. This template will be shifted for each in transit spectrum by planet and system velocity.
    offset : u.Quantity, optional
        Offset where to inject the signal, by default -100*u.km/u.s

    Returns
    -------
    new_spectrum_list : sp.SpectrumList
        Spectrum list with injected signal
    """
    new_spectrum_list = sp.SpectrumList()

    for item in spectrum_list:
        if item.meta['Transit_partial']:
            shifted_template = _shift_spectrum(
                spectrum=template,
                velocities=extract_velocity_field(
                    item,
                    shift_BERV=0,
                    shift_v_sys=-1,
                    shift_v_star=0,
                    shift_v_planet=-1,
                    shift_constant= u.Quantity(-offset),
                )
            )

            new_spectrum_list.append(
                sp.Spectrum1D(
                    spectral_axis=item.spectral_axis,
                    flux=(item.flux.value *
                          shifted_template.flux.value) * item.flux.unit,
                    uncertainty=item.uncertainty,
                    meta=item.meta,
                    mask=np.isnan(item.flux.value)
                )
            )
        else:
            new_spectrum_list.append(item)

    return new_spectrum_list

#%% TEST Inject SCARLET model into data # vaulato 

def inject_SCARLET_model(
    spectrum_list,                   # List of input spectra
    scarlet_model_path,             # Path to SCARLET model
    species='Fe',                   # Which species to inject (e.g., 'Fe')
    resolution=120000,              # Target resolution (e.g., HARPS = 120000)
    injection_factor=1,             # +1 = normal, -1 = negative injection
    net_shift_offset=-7.8,          # Offset to shift injected RV grid [km/s]
    planet_params=None              # Planet parameters object (planet_parameters())
):
    import numpy as np
    import matplotlib.pyplot as plt
    from astropy import units as u
    from astropy.table import Table
    import specutils.spectra.spectrum_list as sp
    

    if planet_params is None:
        planet_params = planet_parameters()

    # Extract BJDs from spectra
    bjds = np.array([s.meta['bjd'].value for s in spectrum_list], dtype=float)
    nexposures = len(bjds)
    npixels = len(spectrum_list[0].spectral_axis)

    # Load SCARLET model
    model = Table.read(scarlet_model_path, format='ascii.ecsv', delimiter=',')
    model_wave = (model['wave'].data * u.um).to(u.AA)
    model_flux = model[f'dppm[{species}]'].data

    # Degrade resolution
    planet_model_wave, broadened_model_flux = BroadenSpecQuick(
        wave=model_wave,
        flux=model_flux,
        end_resolution=resolution
    )

    # Generate Transit Grid
    ConstTransitGrid = GenTransitGrid(
        planet_params,
        bjds,
        planet_model_wave,
        broadened_model_flux * np.abs(injection_factor)
    )

    if np.sign(injection_factor) != 1:
        intransit = np.where(ConstTransitGrid[:, 0] != 1.)[0]
        ConstTransitGrid[intransit, :] = 2 - ConstTransitGrid[intransit, :]

    # Calculate orbital phase and velocity
    perDay = planet_params.per / 86400  # seconds to days
    planet_phases = ((bjds - planet_params.tt) / perDay) % 1
    phases = flip_transit_phases(planet_phases)
    planet_vels = planet_params.Kp * np.sin(2 * np.pi * planet_phases)
    net_pla_shifts = planet_vels + net_shift_offset  # [km/s]

    # Doppler shift wavelength grid for each exposure
    planet_wave_matrix = planet_model_wave * (1 + net_pla_shifts[:, None] / 299792.458)

    # Build the transit matrix by interpolating onto each exposure's wavelength grid
    transit_mat = np.zeros((nexposures, npixels))
    for i in range(nexposures):
        transit_mat[i] = np.interp(
            spectrum_list[i].spectral_axis.value,
            planet_wave_matrix[i],
            ConstTransitGrid[i]
        )

    # Wrap in adapted models
    adapted_models = sp.SpectrumList([
        sp.Spectrum1D(
            flux=transit_mat[i] * u.dimensionless_unscaled,
            spectral_axis=spectrum_list[i].spectral_axis
        ) for i in range(nexposures)
    ])

    # Inject model into data
    injected_spec_list = sp.SpectrumList()
    for model_spec, original_spec in zip(adapted_models, spectrum_list):
        injected = sp.Spectrum1D(
            flux=original_spec.flux * (model_spec.flux - (injection_factor * (1 - model_spec.flux))),
            spectral_axis=original_spec.spectral_axis,
            uncertainty=original_spec.uncertainty,
            meta=original_spec.meta.copy()
        )
        injected_spec_list.append(injected)

    return injected_spec_list, adapted_models






