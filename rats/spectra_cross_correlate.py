"""
Cross-correlation functions of the RATS package.

"""

import astropy
import specutils as sp
import numpy as np
from functools import singledispatch
import astropy.units as u
from astropy.table import Table
import rats.spectra_manipulation as sm
import rats.spectra_manipulation_subroutines.calculation as smcalc
import logging
import astropy.nddata as nd
from rats.utilities import default_logger_format, time_function
from itertools import repeat
from mpire import WorkerPool, cpu_count
import matplotlib.pyplot as plt

NUM_CORES = cpu_count() - 1
#%% Setting up logging
logger = logging.getLogger(__name__)
logger = default_logger_format(logger)

# vaulato
def load_SCARLET_model(
        filepath: str,
        specie: str,
        ) -> sp.Spectrum1D:
    
    
      model = Table.read(filepath, format='ascii.ecsv', delimiter=',')
      model_wave = (model['wave'].data*u.um).to(u.AA) # to convert from microns to Angstrom units
      model_dppm_all = (model['dppm'].data) / 1000000. # divide by 1 million to convert ppm units
      model_dppm_specie = (model['dppm[{}]'.format(specie)].data) / 1000000. # divide by 1 million to convert ppm units
    
      # print(model_wave)
      # print(model_dppm_all)
      # print(model_dppm_specie)
    
      # To properly order the model wavelengths and corresponding fluxes
      ind = np.argsort(model_wave)
      sorted_wave = model_wave[ind]
      ind_same_pixels = np.argwhere(np.diff(sorted_wave) != 0) # it might happen that 2 (or more) consecutive pixels have the same wavelength value so that the difference is = 0
      sorted_wave = sorted_wave[ind_same_pixels]
      sorted_wave = np.squeeze(sorted_wave)
      new_flux_specie = model_dppm_specie[ind][ind_same_pixels]
      new_flux_specie = new_flux_specie * u.dimensionless_unscaled
      new_flux_specie =np.squeeze(new_flux_specie)
    
    
    
      # Create the planetary atmospheric model template spectrum ordered
      planet_atmo_template = sp.Spectrum1D(
          spectral_axis = sorted_wave,
          flux = new_flux_specie,
          uncertainty = astropy.nddata.StdDevUncertainty(np.zeros_like(sorted_wave.value)),
          )
      
      return planet_atmo_template

def interpolate_model_to_data(
    template_model: sp.Spectrum1D,
    observed_spectrum: sp.Spectrum1D | sp.SpectrumList
    ) -> sp.Spectrum1D:
    """
    Interpolates a template model spectrum onto the wavelength grid
    of an observed spectrum or spectrum list.

    Parameters
    ----------
    template_model : sp.Spectrum1D
        The atmospheric template model spectrum to interpolate.

    observed_spectrum : sp.Spectrum1D or sp.SpectrumList
        The observed data (single spectrum or list of spectra).
        If a list, assumes all spectra share the same wavelength grid.

    Returns
    -------
    new_template_model : sp.Spectrum1D
        The template model resampled onto the observed wavelength grid.
    """
    import scipy
    import numpy as np

    # If observed_spectrum is a list, take the first one
    if isinstance(observed_spectrum, sp.SpectrumList):
        observed_axis = observed_spectrum[0].spectral_axis
    else:
        observed_axis = observed_spectrum.spectral_axis

    # Build the interpolator
    flux_interpolation = scipy.interpolate.CubicSpline(
        template_model.spectral_axis.value,
        template_model.flux.value,
        extrapolate=False
    )

    # Evaluate on observed grid
    interpolated_flux = flux_interpolation(
        observed_axis.to(template_model.spectral_axis.unit).value
    )

    # Attach units
    interpolated_flux = interpolated_flux * template_model.flux.unit

    # Return a new Spectrum1D
    new_template_model = sp.Spectrum1D(
        spectral_axis = observed_axis,
        flux = interpolated_flux,
        uncertainty = astropy.nddata.StdDevUncertainty(np.zeros_like(interpolated_flux))
    )

    return new_template_model

   
#%%
@time_function
def cross_correlate_list(
    spectrum_list: sp.SpectrumList,
    model: sp.Spectrum1D,
    velocities: u.Quantity = np.arange(-200, 200.5, 0.5) * u.km/u.s,
    sn_type: str | None = None,
    force_multiprocessing: bool = True) -> sp.SpectrumList:
    """
    Cross-correlate branch for sp.Spectrum1D objects. 

    Parameters
    ----------
    spectral_data : sp.SpectrumList
        Spectrum to cross-correlate with model. Each spectrum must be of the same shape as model.
    model : sp.Spectrum1D | sp.SpectrumCollection
        Model template that is cross-correlated with spectrum. Must be same type and shape as spectrum, unless spectrum is a SpectrumList. In that case, each spectrum must be of the same shape as the model.
    velocities : u.Quantity, optional
        Range of velocities to cross-correlate over, by default np.arange(-200,200,0.5)*u.km/u.s
    sn_type : str | None, optional
        Type of weights to use, by default None. Check smcalc._gain_weights_list() for options.

    Returns
    -------
    CCF : sp.SpectrumList
        CCF of spectrum list and model. Length of the list is the same as the spectral data. Shape of individual spectrum is the same as the model and each spectrum of spectral data.
    """
    
    for spectrum in spectrum_list:
        assert (spectrum.spectral_axis == model.spectral_axis).all(), 'Spectrum and model have different spectral axis.'
    
    CCF_flux = np.zeros_like([velocities.value]*len(spectrum_list))
    
    if force_multiprocessing:
        logger.warning('Starting multiprocessing - CCF calculation | This is extremely memory heavy.')
        weights = smcalc._gain_weights_list(spectrum_list, sn_type= sn_type)
        flux_list = astropy.nddata.NDDataArray([item.flux for item in spectrum_list])
        flux_list = np.nan_to_num(flux_list.data, nan=0.0)
        
        with WorkerPool(n_jobs=NUM_CORES, shared_objects=(flux_list, weights, model)) as pool:
            CCF_flux = pool.map(_CCF_multiprocessing_wrapper,
                                velocities,
                                progress_bar=True,
                                chunk_size=1)
        CCF_flux = CCF_flux.reshape(len(velocities), len(spectrum_list)).T
        logger.warning('Finished multiprocessing - CCF calculation')
    else:
        for ind, velocity in enumerate(velocities):
            logger.info(f'Calculation of velocity {velocity} | progress: {(ind/len(velocities)*100):.2f}%')
            # We are shifting model, not the spectrum list, hence the reverse sign
            shifted_model = sm._shift_spectrum(
                spectrum= model,
                velocities= [-velocity]
                )
            flux_list = astropy.nddata.NDDataArray([item.flux for item in spectrum_list])
            
            CCF_flux[:, ind] = _calculate_CCF_single_velocity(
                spectrum_list= spectrum_list,
                shifted_model= shifted_model,
                flux_list= flux_list,
                sn_type= sn_type)
        
    CCF_list = sp.SpectrumList()
    
    for (row, spectrum) in zip(CCF_flux, spectrum_list):
        CCF_list.append(
            sp.Spectrum1D(
                spectral_axis = velocities,
                flux = row * u.dimensionless_unscaled,
                meta= spectrum.meta,
                )
            )
    return CCF_list

def _CCF_multiprocessing_wrapper(shared_objects: tuple,
                                 velocity: u.Quantity, # Iterated
                                 ) -> astropy.nddata.NDDataArray:
    """
    CCF calculation wrapper for multiprocessing function. It is a 2-step function of first shifting the template model and then calculation of the CCF array.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list which to cross-correlate with the template
    model : sp.Spectrum1D | sp.SpectrumCollection
        Template model which is being cross-correlated with the spectrum_list.
    velocity : u.Quantity
        Velocity by which to shift the template.
    sn_type : str | None
        Type of weighting used. For options, check smcalc._gain_weights_list() function.

    Returns
    -------
    CCF_flux : astropy.nddata.NDDataArray
        The CCF values for all spectra in spectrum list.
    """
    # flux_list = shared_objects[0]
    # weights= shared_objects[1]
    # model =shared_objects[2]
    shifted_model = sm._shift_spectrum(
        spectrum= shared_objects[2],
        velocities= [-velocity]
        )
    CCF_flux = _calculate_CCF_single_velocity_test(
        weights= shared_objects[1],
        shifted_model= shifted_model,
        flux_list= shared_objects[0],
        )
    return CCF_flux

#%%
def _calculate_CCF_single_velocity(spectrum_list: sp.SpectrumList,
                                   shifted_model: sp.Spectrum1D | sp.SpectrumCollection,
                                   flux_list: astropy.nddata.NDDataArray,
                                   sn_type: str | None = None) -> astropy.nddata.NDDataArray:
    """
    Calculate CCF values for single velocity, provided spectrum list and shifted model.

    Parameters
    ----------
    spectrum_list : sp.SpectrumList
        Spectrum list on which to cross-correlate the model.
    shifted_model : sp.Spectrum1D | sp.SpectrumCollection
        Shifted model which to cross-correlate
    sn_type : str | None, optional
        Type of weights to use, by default None. Check smcalc._gain_weights_list() for options.

    Returns
    -------
    CCF_value : astropy.nddata.NDDataArray
        The value of CCF of all spectra for given velocity. The shape is the length of the spectrum_list.
        
    """

    assert type(spectrum_list[0]) == type(shifted_model), "Type of spectrum and shifted model is not same"

    # Allocate arrays
    weights = smcalc._gain_weights_list(spectrum_list, sn_type= sn_type)
    model_flux = np.repeat(shifted_model.flux[np.newaxis, :], len(spectrum_list), axis=0)

    # Run the calculation of weighted CCF
    match type(shifted_model):
        case sp.Spectrum1D:
            true_weight = weights.multiply(model_flux)
            CCF_Flux = flux_list.multiply(true_weight)
            CCF_value = np.nansum(CCF_Flux, axis=1) / np.nansum(true_weight, axis=1)
        case sp.SpectrumCollection:
            true_weight = weights.multiply(model_flux)
            CCF_Flux = flux_list.multiply(true_weight)
            CCF_value = np.apply_over_axes(np.nansum, CCF_Flux, [1,2]) / np.apply_over_axes(np.nansum, true_weight, [1,2])
    return CCF_value

def _calculate_CCF_single_velocity_test(weights: astropy.nddata.NDDataArray,
                                   shifted_model: sp.Spectrum1D | sp.SpectrumCollection,
                                   flux_list: astropy.nddata.NDDataArray
                                   ) -> astropy.nddata.NDDataArray:

    if type(shifted_model) == sp.SpectrumCollection:
        raise NotImplementedError('Not supported yet!')

    template = shifted_model.flux[:, np.newaxis] * weights.data.T
    template = template / np.nansum(template,axis=0)
    template = np.nan_to_num(template, nan=0.0)
    
    return np.diag(flux_list @ template)


#%% TEST KP-VSYS map vaulato

  
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
import numpy as np
import scipy.interpolate
import astropy.units as u

def rv_function(phases, kp_values, v_systemic):
    return kp_values * np.sin(2.0 * np.pi * phases) + v_systemic

def two_d_gaussian(coords, amplitude, xo, yo, sigma_x, sigma_y, offset):
    x, y = coords
    xo = float(xo)
    yo = float(yo)
    g = offset + amplitude * np.exp(
        -(((x - xo) ** 2) / (2 * sigma_x ** 2)
          + ((y - yo) ** 2) / (2 * sigma_y ** 2))
    )
    return g.ravel()

def compute_kp_vsys_map_emission_refactored(
    ccf_trail,
    period,
    v_systemic=0.0,
    kp_range=(50, 300, 1.0),
    vsys_range=(-200, 200, 1.0),
    signal_region=(-20, 20),
    smoothing_sigma=(1.0, 1.0),  # in pixels
    compute_snr_flag=True
):
    velocities = ccf_trail[0].spectral_axis.to_value(u.km/u.s)
    print('velocities=', velocities)
    phases = np.array([s.meta['Phase'].data for s in ccf_trail])
    print('phases=', phases)
    flux_matrix = np.array([
        s.flux.value - np.nanmean(s.flux.value)
        for s in ccf_trail
    ]).T
    print('flux matrix .T=', flux_matrix)

    kp_values = np.arange(*kp_range)
    cut_x = np.arange(*vsys_range)
    print('kp values=', kp_values)
    print('cut x=', cut_x)

    summed_CCF = np.zeros((len(cut_x), len(kp_values)))
    print('summed CCF=', summed_CCF)

    for k_idx, kp in enumerate(kp_values):
        shifted_fluxes = np.zeros((len(cut_x), len(phases)))


        for p_idx, phase in enumerate(phases):
            rv_shift = rv_function(phase, kp, v_systemic)
            
            shifted_velocities = velocities - rv_shift
            
            interp_func = scipy.interpolate.interp1d(
                shifted_velocities, flux_matrix[:, p_idx],
                kind='linear', bounds_error=False, fill_value=np.nan
            )
            shifted_fluxes[:, p_idx] = interp_func(cut_x)
        
        
        summed_CCF[:, k_idx] = np.nanmean(shifted_fluxes, axis=1)
    print('shifted fluxes=', shifted_fluxes)
    print('summed_CCF[:, k_idx]=', summed_CCF[:, k_idx])
    print('rv shift=', rv_shift)
    print('shifted velocities=', shifted_velocities)

    # Optional smoothing
    if smoothing_sigma is not None:
        summed_CCF = gaussian_filter(summed_CCF, sigma=smoothing_sigma)

    snr_map, max_snr = None, None
    peak_fit = None

    if compute_snr_flag:
        noise_level = np.nanstd(summed_CCF)
        snr_map = summed_CCF / noise_level

        vsys_mask = (cut_x >= signal_region[0]) & (cut_x <= signal_region[1])
        signal_slice = snr_map[vsys_mask, :]

        max_snr = np.nanmax(signal_slice) if np.any(vsys_mask) else np.nan

        # Optional: fit 2D Gaussian to peak
        try:
            y_vals = kp_values
            x_vals = cut_x[vsys_mask]
            X, Y = np.meshgrid(x_vals, y_vals, indexing='ij')
            Z = signal_slice

            initial_guess = (
                np.nanmax(Z),            # amplitude
                0.0,                     # x center (Vsys)
                y_vals[np.argmax(np.nanmax(Z, axis=0))],  # y center (Kp)
                5.0, 20.0,               # sigma_x, sigma_y
                0.0                      # offset
            )
            popt, _ = curve_fit(
                two_d_gaussian,
                (X, Y), Z.ravel(),
                p0=initial_guess,
                maxfev=10000
            )
            peak_fit = {
                'amplitude': popt[0],
                'vsys': popt[1],
                'kp': popt[2],
                'sigma_vsys': popt[3],
                'sigma_kp': popt[4],
                'offset': popt[5]
            }
        except Exception as e:
            print(f"Gaussian fit failed: {e}")
            peak_fit = None

    return {
        'cut_x': cut_x,
        'kp_values': kp_values,
        'summed_CCF': summed_CCF,
        'snr_map': snr_map,
        'max_snr': max_snr,
        'peak_fit': peak_fit
    }
  
    
    

import matplotlib.pyplot as plt

def plot_kp_vsys_map(results, use_snr_map=True, cmap='inferno', vmin=None, vmax=None):
    x = results['cut_x']
    y = results['kp_values']
    z = results['snr_map'] if use_snr_map else results['summed_CCF']

    extent = [x[0], x[-1], y[0], y[-1]]
    plt.figure(figsize=(10, 6))
    plt.imshow(z, aspect='auto', extent=extent, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(label='SNR' if use_snr_map else 'Summed CCF')
    plt.xlabel("Systemic Velocity Vsys [km/s]")
    plt.ylabel("Radial Velocity Semi-Amplitude Kp [km/s]")
    plt.axvline(0, color='k', linestyle='--', alpha=0.5)

    # Plot fitted peak if available
    # if results.get("peak_fit") is not None:
    #     peak = results["peak_fit"]
    #     plt.scatter(peak['vsys'], peak['kp'], color='cyan', edgecolor='k', s=100, label='Fitted Peak')
    #     plt.legend()

    plt.tight_layout()
    plt.show()





