#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 16 12:04:14 2022

Template for transmission spectroscopy pipeline using the RATS (Rapid Analysis of Transmission Spectra) package.

Right now, there is no combinning instruments functionality. Therefore, use only single instrument data.

In summary, the steps are:
    0. Download data from DACE (other sources to be added)
    1. Change the requested strings to relevant values:
        1. data_directory = 'Add_directory_of_the_data_as_extracted_from_DACE'
        2. main_directory = 'Add_main_directory_of_the_project'
        3. planet_name= 'Name_of_the_planet_as_defined_by_NASA_archive'
    2. By using the single_use module, create a tree directory automatically, and move the downloaded spectra to assumed directory. The extraction is done automatically, as it also replaces the ":" to "_" in the names, which breaks on the FAT filesystems.
    3. Run molecfit. By default, this is interactivelly run for each night separately. After it is run once, this function is skipped.
    4. Load system parameters. This is done through the NASA API TAP system. The system parameters class is not just a parameters container, it also includes multiple functionalities for the spectra, like calculation of velocities.
        1. The relevant system parameters can be printed out with provided method.
    5. Load all data. Right now this assumes ESO HARPS/NIRPS/ESPRESSO data, which uses the same DRS and format. Additional instruments will be added as needed/requested.
        1. Each spectrum is a specutils.Spectrum1D (S1D, 1D spectrum) or specutils.SpectrumCollection (S2D, 2-D echelle spectrum) object. These object have several attributes:
            1. spectral_axis : Wavelength or velocity (CCF) of given spectrum. Must be a astropy.units.Quantity
            2. flux : Flux of given spectrum. Must be a astropy.units.Quantity.
            3. uncertainty : Uncertainty of the spectrum. Must be a astropy.nddata.StdDevUncertainty object. This object propagades the uncertainties automatically, whenever the specutils/ astropy.nddata numerical operations are done. If using functions that are not provided by astropy/specutils (e.g., trigonometric functions), a wrapper is also provided using the uncertainties package.
            4. meta : This is a dictionary holding any additional information for the spectrum. In particular, velocities of the star and planet, in/out-of transit flags, phase, rest frame informations and spectrum observation condition (seeing, airmass, etc) are provided.
            5. mask : Mask for the spectrum. By default, astropy/specutils do not apply them. If need to be applied, there is a function in the spectra_manipulation module.
            6. Few other attributes that are irrelevant for the discussion. However, there is the wcs attribute (World Coordinate System), which is not pickle-able by pickle package. If need to pickle the objects, use the dill package.
    6. Standard transmission spectroscopy reduction:
        0. Run telluric correction (done in step 3. already). The output needs to be loaded by mol.molecfit_new_output() method
        1. Re-interpolate the spectra on the common wavelength grid.
        2. Normalize the spectrum.
        3. Shift spectra to rest frame of the star
        4. Calculate master-out spectrum
        5. Apply master-out correction on the entire dataset.
        6. Shift spectra to rest frame of the planet.
        7. Calculate master-in (combined transmission) spectrum.
        8. Characterize the combined transmission spectrum


@author: chamaeleontis
"""
# =============================================================================
# TODO:
# plots
# =============================================================================
#%% Importing libraries
# Rats library - custom TS pipeline
import rats
import rats.load.eso as eso # Loading ESO instruments
import rats.parameters as para # System parameters
import rats.single_use as su # Single use functions
import rats.plot_spectra as ps # Spectra plotting
import rats.load.molecfit as molload # Molecfit loading functions
import rats.spectra_manipulation as sm # Spectra manipulation
import rats.table as tab # Table creation
import rats.plot_functions as pf # Plot functions
from rats.utilities import default_logger_format
# import rats.molecfit as mol # Molecfit loading functions
import rats.spectra_cross_correlate as ccf # CCF functions
import rats.run_molecfit_all as mol # Functions to run molecfit
# Matplotlib and seaborn
import matplotlib as mpl
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import seaborn as sns
# Astropy and specutils
import specutils as sp
import astropy.units as u
import astropy.constants as con
import astropy.io.fits as fits
# Others
import numpy as np
import os
import logging
#%% Setup logging
logger = logging.getLogger(__name__)
logger = default_logger_format(logger)
#%% Select type of plots (normal vs dark mode)
# import rats.matplotlib_style_sheets.dark_mode_presentation
#%% Flags to force loads and skips of functions
force_load = False # True = Loads output of functions instead of Calculation
force_skip = False # True = Skips running the function instead of loading/calculation
force_multiprocessing = False
#%% Setup of directories and movement of files from downloaded folder
# FIXME: Change the filepaths
data_directory = '/Users/valentinavaulato/Documents/PhD/Works/rats/HAT-P-70b/data_raw/'
main_directory = '/Users/valentinavaulato/Documents/PhD/Works/rats/HAT-P-70b'
save_directory = main_directory + '/saved_data'
figure_directory = main_directory + '/figures'

# For multiple instruments, need to define multiple directories
#%% Movement of data to predefined directory tree
# FIXME: Run once, then comment/remove this cell. 
# If not commented, it will be ignored as long as the zip file downloaded from DACE has been extracted.
# TODO: Do an assert test on existence of files instead
su.setup_routine(original_directory= data_directory,
                 main_directory= main_directory,
                 file_types= ['S1D',
                              'S2D',
                              'CCF'
                              ],
                 rerun= False
                 )
#%% Run molecfit all
# mol.run_molecfit_all(main_directory)
#%% Change to working directory
os.chdir(main_directory)
#%% Loading parameters
# FIXME: Change the name of the system
system_parameters = para.SystemParametersComposite(
    filename= save_directory + '/system_parameters.pkl'
    )
system_parameters.load_NASA_CompositeTable_values(
    planet_name= 'HAT-P-70 b',
    force_load=False
    )
#%% Check the original references!
# FIXME: Check that the system values are correct and correct those that are not manually
#     Keep in mind, the code will run as long as you define the name of the planet above, 
#     but it doesn't take necessarilly the best values for your system!
# Use this as a first quick check only.
# =============================================================================
# Print the system parameter values
# =============================================================================
system_parameters.print_main_values()
# =============================================================================
# Create system parameters table
# This will print out latex code in the console to copy-paste into your papere
# =============================================================================
# sys_para.create_system_table()

#%% Get equivalency and custom units for given system
# FIXME 
# equivalency_transmission, F_lam, R, R_plam, delta_lam, H_num = sm.custom_transmission_units(system_parameters)

#%% Loading data
# FIXME: Decide on S1D or S2D spectra
# =============================================================================
# S1D - simplest to use, by default
# =============================================================================
data_raw_A = eso.load_all(main_directory= main_directory,
                          spectra_format= 'S1D',
                          fiber= 'A',
                          force_load = False
                          )

# data_raw_B = eso.load_all(main_directory= main_directory,
#                           spectra_format= 'S1D_SKYSUB',
#                           fiber= 'A',
#                           force_skip = force_skip
#                           )
# =============================================================================
# S2D - easiest to handle after order extraction, molecfit correction annoying
# Good for single species check
# =============================================================================
# data_raw_A_test, data_raw_A_test = eso.load_all(directory_spectra, 'Fiber_A', 'S2D')
# data_raw_s2d_B, data_deblaze_s2d_B = eso.load_all(directory_spectra, 'Fiber_B', 'S2D')
# =============================================================================
# Molecfit corrected spectra
# =============================================================================
# data_raw_A, telluric_profiles, data_uncorrected = molload.molecfit_output(
#                         main_directory = main_directory,
#                         spectrum_type='S1D',
#                         mask_threshold= 0.
#                         )
#%% Telluric quality control
# =============================================================================
# Calculates master of uncorrected and telluric corrected spectra
# Overplot it with telluric profile to check for potential spurious feature
# =============================================================================



#%% Define phases, velocities and transit values
system_parameters.spectra_transit_flags(data_raw_A)
system_parameters.calculate_velocities_list(data_raw_A)
system_parameters.add_velocity_system_in_list(data_raw_A)

#%% Print observation log output
tab.observation_log(data_raw_A)

#%% Plot both fibers combined
# =============================================================================
# Plot both masters combined
# TODO: Create a function for this and define it here
# =============================================================================

#%% Removing low SNR spectrum
# =============================================================================
# Filtering bad spectra
# Common issues are: 
# Low SNR (<10)
# High airmass (>2.2 for ESPRESSO, or >2)
# Removing entire night (weather conditions)
# See documentation of sm.get_sublist() function for more information 
# =============================================================================
# data_raw_A = sm.get_sublist(data_raw_A,'Night_num',1,mode='equal') #

#%% Run the pipeline on single nights
# =============================================================================
# Comment/Uncomment whether you want to run the reduction on single nights
# 'Night_num' = 1, 2, ..., N := ID number of the night you want to reduce
# =============================================================================
# data_raw_A = sm.get_sublist(data_raw_A,'Night_num',1,mode='equal')

#%% Create observational log + table
# =============================================================================
# Observation log - create table and plot
# TODO: Define orders at which to take SNR
# =============================================================================
'''Table already saved in corresponding directory'''
# plt.rcParams["figure.figsize"] = 9.26, 11.24
# obs_log = para.observations_log(data_deblaze_s1d,orders = [])
# #%%
# table = tab.table_obs_log(obs_log,[])
# fig_list = ps.plot_obs_log(obs_log,sys_para,orders=[])
# plt.rcParams["figure.figsize"] = 18.52, 11.24
# for ii in range(2):
#     fig_list[ii][0].savefig(figure_directory+'obs_log%i.pdf'%(ii))

#%% Check master of Fiber A and B
# =============================================================================
# Master of Fiber A and B - comparison
# TODO: 
    # Add telluric profile to this plot
    # Write as a function
# =============================================================================
# master_A = sm.calculate_master_list(data_deblaze_s1d,sn_type='None')
# master_B = sm.calculate_master_list(data_deblaze_B,sn_type='None')

# fig,axs = plt.subplots(2,sharex=True)
# ni = 0
# axs[0].plot(master_A[ni].spectral_axis,master_A[ni].flux)
# axs[1].plot(master_B[ni].spectral_axis,master_B[ni].flux)

# fig,axs = plt.subplots(2,sharex=True)
# ni = 1
# axs[0].plot(master_A[ni].spectral_axis,master_A[ni].flux)
# axs[1].plot(master_B[ni].spectral_axis,master_B[ni].flux)

#%% Rebinning and normalizing spectra
# =============================================================================
# Rebinning to common wavelength frame and normalizing spectra
# Replace the input of sm.binning list for S2D spectra
# TODO: Replace these functions with save/load-able pickles for the code to run faster
# =============================================================================
data_raw_A = sm.sort_spectrum_list(data_raw_A,
                                   force_skip = force_skip
                                   )
data_binned = sm.binning_list(data_raw_A,
                              force_skip = force_skip
                              )
data_normalized = sm.normalize_list(data_binned,
                                    force_load = force_load,
                                    force_skip = force_skip
                                    )

#%% Correction of cosmic rays
# =============================================================================
# OPTIMIZE: Check for this function and see if it can't be optimized
# =============================================================================
# Correction threshold is 5-sigma
data_cosmic_corrected = sm.cosmic_correction_all(data_normalized,
                                                 force_load = force_load,
                                                 force_skip = force_skip
                                                 )

#%% OH emission lines masking 
# =============================================================================
# Masking of telluric OH emission lines
# =============================================================================

linelist_path = '/Users/valentinavaulato/Documents/PhD/Works/SCARLET/HRS_tools/HRS_tools/Oliva+2015_OH_lines.csv'

data_telluric_OH_masked = sm.mask_OH_lines_in_spectrum_list(
        data_cosmic_corrected,
        linelist_path,
        mask_width_const = 1.5, # 1.0
        mask_width_mult = 0.1, # 0.08
        line_strength_cutoff = 0.0,
        RV_shift = 0,
        pkl_name = 'OH_lines_masked.pkl'
        ) 
 
#%% Mask bad regions
# =============================================================================
# Masking bad regions
# =============================================================================

sr = sp.SpectralRegion(9000*u.AA, 9804*u.AA) + sp.SpectralRegion(17995*u.AA, 20000*u.AA) + sp.SpectralRegion(13450*u.AA, 14465*u.AA) 

data_masked = sm.spec_list_mask_region(data_telluric_OH_masked, sr)

#%% PCA
# =============================================================================
# Principal Component Analysis to correct for tellurics
# =============================================================================
data_PCA_corrected = sm.apply_pca_all(data_masked, 
                            ncomps=1,
                            force_load = False,
                            force_skip = False,
                            pkl_name = 'PCA_corrected.pkl')

#%%
plt.plot(data_PCA_corrected[10].spectral_axis, data_PCA_corrected[10].flux)

# print(type(data_PCA_corrected))
# print(type(data_PCA_corrected[0]))
# print(type(data_PCA_corrected[0].flux))
# print(isinstance(data_PCA_corrected[0].flux, u.Quantity))


#%% Moving to rest frame of star
# =============================================================================
# Move from rest frame of Earth to rest frame of Star
# Careful for BERV value, different format work differently
# New DRS tend to correct BERV by themselves
# TODO: Replace these functions with save/load-able pickles for the code to run faster
# =============================================================================
# force_load = True  := forces the loading of the output data_SRF.pkl file
# force_load = False := runs the function from scratch
# force_skip = True := forces the function to skip at all
# force_skip = False := does not do anything to the function

data_SRF = sm.shift_list(data_PCA_corrected,
                                 shift_BERV=0,
                                 shift_v_sys = 1,
                                 shift_v_star = 1,
                                 shift_v_planet = 0,
                                 force_load = False, 
                                 force_skip = False, 
                                 pkl_name = 'data_SRF.pkl'
                                 )
# data_SRF = sm.normalize_list(data_SRF)

#%% Master out calculation and correction
# =============================================================================
# Calculate the master out and correct for it
# If RM effect is significant, include the obliquity and vsini values
# =============================================================================
# master_SRF_out = sm.calculate_master_list(data_masked,
#                                           key = 'Transit_partial',
#                                           value =False,
#                                           method='median',
#                                           force_load = force_load,
#                                           force_skip = force_skip,
#                                           pkl_name = 'master_out_SRF.pkl'
#                                           )

## I don't need to call the following function because working in emission I don't have any in-transit spectrum
## master_SRF_int = sm.calculate_master_list(data_PCA_corrected,
##                                           key = 'Transit_partial',
##                                           value =True,
##                                           force_load = force_load,
##                                           force_skip = force_skip,
##                                           pkl_name = 'master_in_SRF.pkl'
##                                           )

# data_out_corrected = sm.master_out_correction(data_masked,
#                                                  master_SRF_out,
#                                                  force_load = force_load,
#                                                  force_skip = force_skip,
#                                                  pkl_name = 'star_corrected_noRM.pkl'
#                                                  )

#%% Shifting to RF planet
# =============================================================================
# Shift the data to planetary rest frame
# =============================================================================
# data_PRF = sm.shift_list(data_PCA_corrected,
#                                  shift_BERV=0,
#                                  shift_v_sys = 1,
#                                  shift_v_star = 0,
#                                  shift_v_planet = 1,
#                                  force_load = False,
#                                  force_skip = False,
#                                  pkl_name = 'data_PRF.pkl'
#                                  )

#%% Calculation of emission spectrum
# =============================================================================
# Calculate the transmission spectrum and out-of-transit master
# transmission spectrum should have only planetary atmosphere signal (and uncorrected effects like RM and CLV)
# Out of transit spectrum should be flat 
# Until now all the spectra are in units of excess absorption,
# but both transmission_spectrum and out_spectrum with custom units that can be 
# transfered with .to(unit) command (F, R_plam, H_num, delta_lam) 
# =============================================================================
# index 0 [0] := emission master spectrum out of all nights combined
# index 1 [1] := emission master spectrum out of each single night

# emission_spectrum = sm.calculate_master_list(data_SRF,
#                                                  key = None,
#                                                  value =True,
#                                                  method = 'median',
#                                                  sn_type= None,
#                                                  force_load = False,
#                                                  force_skip = False,
#                                                  pkl_name =  'emission_spectrum.pkl'
#                                                  )

# new_mask_flux = np.isnan(emission_spectrum[0].flux)
# new_mask_err = np.isnan(emission_spectrum[0].uncertainty.array)
# new_mask = np.logical_or(new_mask_flux, new_mask_err)
# regions = sm.mask_shift(emission_spectrum[0].spectral_axis, new_mask, n_expand=2)
# emission_spectrum[0] = sm.exciser_fill_with_nan(emission_spectrum[0], regions)

#%% Load SCARLET template model

filepath = '/Users/valentinavaulato/Documents/PhD/Works/SCARLET/scarlet_results/HAT_P_70_b_atmospheric_models/FwdRuns_0.38_2.5_1/HAT_P_70_b/HAT_P_70_b_Metallicity1_CtoO0.54_pQuench1e-99_TpTp1_Spectrum_FullRes.csv'

filepath_boost = '/Users/valentinavaulato/Documents/PhD/Works/SCARLET/scarlet_results/HAT_P_70_b_atmospheric_models/FwdRuns_0.38_2.5_1/HAT_P_70_b/HAT_P_70_b_Metallicity1_CtoO0.54_pQuench1e-99_TpTp1_Spectrum_FullRes_Fex1000.csv'

specie = 'Fe'
template_model = ccf.load_SCARLET_model(filepath, specie)

# new_template_model = ccf.interpolate_model_to_data(template_model, emission_spectrum)
new_template_model = ccf.interpolate_model_to_data(template_model, data_SRF)

#%%

# scarlet_path = '/Users/valentinavaulato/Documents/PhD/Works/SCARLET/scarlet_results/HAT_P_70_b_atmospheric_models/FwdRuns_0.38_2.5_1/HAT_P_70_b/HAT_P_70_b_Metallicity1_CtoO0.54_pQuench1e-99_TpTp1_Spectrum_FullRes.csv'

# spec_list, model_list = sm.inject_SCARLET_model(
#     spectrum_list=data_SRF,
#     scarlet_model_path=scarlet_path,
#     species='Fe',
#     resolution=80000,
#     injection_factor=1,
#     net_shift_offset=0,
#     planet_params=None
# )


#%%
# data_SRF = sp.SpectrumList([item.subtract(np.nanmean(item.flux, handle_meta='first_found')) for item in data_SRF])

# data_PRF = sp.SpectrumList([data_SRF, data_SRF])

#%% Cross-correlation trail plot
cross_correlation_trail = ccf.cross_correlate_list(
                                data_SRF, 
                                model = new_template_model,
                                velocities = np.arange(-400, 400.5, 0.5) * u.km/u.s, # change as needed
                                force_multiprocessing = False, # if TRUE it crashes because of memory issues
                                sn_type = None,
                                )

#%%

# # import numpy as np
# # import matplotlib.pyplot as plt
# # import astropy.units as u

# # Extract velocities from spectral_axis (assuming all have the same)
# velocities = cross_correlation_trail[2].spectral_axis.to_value(u.km/u.s)

# # Stack flux arrays into 2D array: shape (num_phases, num_velocities)
# ccf_values = np.array([(spec.flux.value - np.nanmean(spec.flux.value)) for spec in cross_correlation_trail])

# # Generate phases evenly spaced between 0 and 1 (orbital phase)
# phases = np.asarray([spectrum.meta['Phase'].data for spectrum in cross_correlation_trail])

# # Plot using pcolormesh (phases on y-axis, velocities on x-axis)
# plt.figure(figsize=(10, 6))
# vmin = np.percentile(ccf_values, 5)   # 5th percentile
# vmax = np.percentile(ccf_values, 95)  # 95th percentile
# plt.pcolormesh(velocities, phases, ccf_values, shading='auto', cmap='viridis', vmin=vmin, vmax=vmax)

# plt.colorbar(label='CCF')
# plt.xlabel('Velocity (km/s)')
# plt.ylabel('Orbital Phase')
# plt.show()

#%% 1D cross correlation emission spectrum
# cross_correlation_emission_spec = ccf.cross_correlate_list(
#                                 emission_spectrum, 
#                                 model = new_template_model,
#                                 velocities = np.arange(-400, 400.5, 0.5) * u.km/u.s, # change as needed
#                                 sn_type = 'quadratic_error',
#                                 force_multiprocessing = False, # if TRUE it crashes because of memory issues
#                                 )


#%%


results = ccf.compute_kp_vsys_map_emission_refactored(
    ccf_trail=cross_correlation_trail,
    period=2.74432452,
    v_systemic=25.26,
    kp_range=(50, 300, 0.5),
    vsys_range=(-100, 100, 0.5),
    signal_region=(-50, 50),
    smoothing_sigma=(1.5, 1.5)  # try different sigma values!
)

ccf.plot_kp_vsys_map(results, use_snr_map=True, vmin=0, vmax=4)

# Optional: print the fitted peak
# print(results.get('peak_fit'))




