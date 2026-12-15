import gc
import glob
import os
import time

from astropy import coordinates
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import chain
import logging
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats
from sklearn.neighbors import KDTree
from sklearn.linear_model import LinearRegression
import warnings
from erfa import ErfaWarning

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import threading, psutil

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

warnings.filterwarnings("ignore", category=ErfaWarning)

from acsgeodist import acsconstants
from acsgeodist.tools import astro, coords, reader, sip, stat, time as timetools

logger = logging.getLogger(__name__)

N_WRITE = 100

MIN_N_OBS = 3

MAX_N_MODEL = 3

MIN_TIME_RANGE_ASTROMETRY = 1.0
MIN_TIME_RANGE_WRITE = 10.0

ONE_SIGMA   = 68.2689492
THREE_SIGMA = 99.7300204

N_SIGMA_THRESHOLD = np.array([0.0, 3.0, 5.0])

N_PARAMS = np.array([2, 4, 5])

PM = np.full_like(N_PARAMS, 1.0 / 3.0, dtype=float)

LOG_PM = np.log(PM)

HEIGHT  = 0.5 * u.deg
WIDTH   = HEIGHT

MIN_RUWE = 0.8
MAX_RUWE = 1.2

class SourceCollector:
    def __init__(self, wcsRef, q_min=None, q_max=None, min_t_exp=None, min_n_stars=None, max_pos_targs=None,
                 max_sep=None, min_n_epoch=None, min_n_obs=None, min_time_range_astrometry=1.0,
                 min_time_range_write=10.0, rewrite_obsdata=True, max_n_model=2, update_weights=True,
                 use_table_weights=False, tRef=Time(2017.50, format='decimalyear', scale='tcb')):
        self.q_min = 1.e-6
        self.q_max = 0.5
        self.min_t_exp = 99.0
        self.min_n_stars = 10000
        self.max_pos_targs = np.inf
        self.max_sep = 1.0 * u.pix
        self.min_n_epoch = 5
        self.min_n_obs = 10
        self.min_time_range_astrometry = 1.0
        self.n_sigma_threshold = deepcopy(N_SIGMA_THRESHOLD)
        self.tRef = deepcopy(tRef)
        self.wcsRef = deepcopy(wcsRef)
        self.ra0  = self.wcsRef.wcs.crval[0] * u.deg
        self.dec0 = self.wcsRef.wcs.crval[1] * u.deg
        self.c0 = SkyCoord(ra=self.ra0, dec=self.dec0, frame='icrs')
        self.pqr0 = coords.getNormalTriad(self.c0)

        if (q_min is not None):
            self.q_min = q_min
        if (q_max is not None):
            self.q_max = q_max
        if (min_t_exp is not None):
            self.min_t_exp = min_t_exp
        if (min_n_stars is not None):
            self.min_n_stars = min_n_stars
        if (max_pos_targs is not None):
            self.max_pos_targs = max_pos_targs
        if (max_sep is not None):
            self.max_sep = max_sep
        if (min_n_epoch is not None):
            self.min_n_epoch = min_n_epoch
        if (min_n_obs is not None):
            self.min_n_obs = min_n_obs
        if (min_time_range_write is not None):
            self.min_time_range_write = min_time_range_write
        else:
            self.min_time_range_write = MIN_TIME_RANGE_WRITE
        if (min_time_range_astrometry is not None):
            self.min_time_range_astrometry = min_time_range_astrometry
        else:
            self.min_time_range_astrometry = MIN_TIME_RANGE_ASTROMETRY
        if (max_n_model is not None):
            self.max_n_model = max_n_model
        else:
            self.max_n_model = MAX_N_MODEL
        if (update_weights is not None):
            self.update_weights = update_weights
        else:
            self.update_weights = True
        if (use_table_weights is not None):
            self.use_table_weights = use_table_weights
        else:
            self.use_table_weights = True
        if (rewrite_obsdata is not None):
            self.rewrite_obsdata = rewrite_obsdata
        else:
            self.rewrite_obsdata = True


    def collectIndividualSources(self, fit_summary_table_filenames, resids_filenames, outdir='./',
                                 verbose=False, write_tmp_obsdata=False, nCPUs=-1, test=False):
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        n_files = len(resids_filenames)

        logger.info("NUMBER OF FILES: {0:d}".format(n_files))

        all_obsdata_filename = '{0:s}/individualObservations.h5'.format(outdir)
        source_indices_filename = '{0:s}/source_indices.pkl'.format(outdir)
        refcat_filename = '{0:s}/PPMPLXCatalogue_tRef{1:0.1f}.csv'.format(outdir, self.tRef.tcb.decimalyear)
        obsdata_outdir = '{0:s}/obs_data'.format(outdir)

        if ((not os.path.exists(all_obsdata_filename)) or (not os.path.exists(refcat_filename)) or (not os.path.exists(source_indices_filename))):
            start_time_all = time.time()

            cat = None
            df_cat = None
            obsdata = None
            source_indices = []

            nFilesTotal = 0
            nRowsTotal = 0
            tMin, tMax = +np.inf, -np.inf
            tStart, tEnd = +np.inf, -np.inf
            timeRange = 0.0

            logger.info("Collecting sources...")
            file_dict = {}
            obsdata_by_file = []

            df_fit = pd.concat([pd.read_csv(fit_summary_table_filename, comment="#") for fit_summary_table_filename in
                                fit_summary_table_filenames], ignore_index=True)

            n_write = 0
            i0 = 0
            for i_file, resids_filename in enumerate(resids_filenames):
                start_time_read = time.time()
                rootname = os.path.basename(resids_filename).split('_')[0]

                obsdata_by_file.append([])
                file_dict[i_file] = rootname

                df_coeffs = df_fit[df_fit['rootname'].str.contains(rootname) & (df_fit['chip'] == 2)]

                tObs = Time(df_coeffs['time_tcb'].values[0], format='decimalyear', scale='tcb')
                tExp = df_coeffs['tExp'].values[0]
                vaFactor = df_coeffs['vaFactor'].values[0]
                nStars = df_coeffs['nStars1'].values[0]
                posTarg1 = df_coeffs['posTarg1'].values[0]
                posTarg2 = df_coeffs['posTarg2'].values[0]
                posTarg = np.sqrt(posTarg1 ** 2 + posTarg2 ** 2)

                time_tcb = tObs.tcb.decimalyear

                process = (tExp > self.min_t_exp) and (nStars > self.min_n_stars) and (posTarg <= self.max_pos_targs)

                text = "{0:d}/{1:d}: {2:s} {3:0.3f}".format((i_file + 1), n_files, rootname, time_tcb)
                text += " T_EXP = {0:0.1f} s, N_STARS = {1:d}.".format(tExp, nStars)

                if process:
                    df = pd.read_csv(resids_filename)

                    df['vafactor'] = vaFactor
                    df['time_tcb'] = time_tcb
                    df['rootname'] = rootname
                    df['epoch_id'] = i_file

                    ## c = SkyCoord(ra=df['alpha'].values * u.deg, dec=df['delta'].values * u.deg, frame='icrs')
                    ## df['xi'], df['eta'] = wcsRef.wcs_world2pix(df['alpha'].values * u.deg, df['delta'].values * u.deg, 1)

                    selection = (~df[['X', 'Y', 'xi', 'eta']].isna().any(axis=1)) & (df['q'] > self.q_min) & (
                                df['q'] <= self.q_max)

                    df = df.loc[selection].reset_index(drop=True)

                    n_sources = len(df)

                    text += " {0:d}".format(n_sources)

                    df['xi'] = (df['xi'].values * u.pix * acsconstants.ACS_PLATESCALE).to_value(u.arcsec)
                    df['eta'] = (df['eta'].values * u.pix * acsconstants.ACS_PLATESCALE).to_value(u.arcsec)

                    c = coords.getCelestialCoordinatesFromNormalCoordinates(df['xi'].values * u.arcsec,
                                                                            df['eta'].values * u.arcsec,
                                                                            self.c0)

                    c = SkyCoord(ra=c.ra.deg * u.deg, dec=c.dec.deg * u.deg,
                                 pm_ra_cosdec=np.zeros(n_sources) * u.mas / u.yr,
                                 pm_dec=np.zeros(n_sources) * u.mas / u.yr,
                                 obstime=Time(np.full(n_sources, time_tcb), format='decimalyear', scale='tcb'),
                                 distance=1.0e+9 * u.pc, frame='icrs')

                    ## xi, eta = coords.getNormalCoordinates(c, self.pqr0)

                    '''
                    df['xi'] = xi.to_value(u.arcsec)
                    df['eta'] = eta.to_value(u.arcsec)
                    '''

                    if (time_tcb < tMin):
                        tMin = time_tcb
                    if (time_tcb > tMax):
                        tMax = time_tcb
                    if (time_tcb < tStart):
                        tStart = time_tcb
                    if (time_tcb > tEnd):
                        tEnd = time_tcb

                    timeRange = tMax - tMin

                    ## Populate the reference catalog, names list, and observation data
                    ## with the data from the first epochs
                    if (len(source_indices) <= 0):
                        source_indices = [[i + i0] for i in range(n_sources)]
                        cat = SkyCoord(c, copy=True)
                        obsdata = df.copy(deep=True)
                    else:
                        obsdata = pd.concat([obsdata, df], ignore_index=True)

                        ## We do cross-matching with reference catalog after space motions are applied
                        idx, d2d, _ = c.match_to_catalog_sky(cat.apply_space_motion(tObs))

                        d2d_pix = (d2d / acsconstants.ACS_PLATESCALE).decompose()

                        matches = self._match_and_remove_duplicates(idx, d2d_pix)

                        for ii, matchIdx in zip(np.flatnonzero(matches), idx[matches]):
                            source_indices[matchIdx].append(ii + i0)

                        for ii in np.flatnonzero(~matches):
                            source_indices.append([ii+i0])

                        cat = astro.concatenate(cat, c[np.flatnonzero(~matches)])

                    i0 += n_sources
                    if verbose:
                        elapsed_time = time.time() - start_time_read
                        text += " {0:d} {1:d}, dt = {2:0.6f} yr, Elapsed time: {3:s}".format(len(cat), len(obsdata), timeRange, timetools.convertTime(elapsed_time))
                        logger.info(text)

                elif verbose:
                    text += " SKIPPED!"
                    logger.info(text)

                if ((timeRange > self.min_time_range_write) or (i_file == (n_files - 1))):
                    tMin, tMax = time_tcb, -np.inf

                    if test:
                        return cat, obsdata, source_indices

                    if (i_file < (n_files -1)):
                        this_tRef = Time(0.5 * (tStart + tEnd), format='decimalyear', scale='tcb')
                    else:
                        this_tRef = deepcopy(self.tRef)

                    n_write += 1

                    logger.info("N_FILES, N_SOURCES (SO FAR): {0:d} {1:d},".format(i_file+1, len(source_indices))+
                          " N_MEASUREMENTS: {0:d},".format(len(obsdata))+
                          " Time range: {0:0.3f} yr".format(tEnd - tStart))
                    logger.info("Calculating proper motion while updating the reference catalog...")
                    cat, df_cat, obsdata, source_indices = self.generate_astrometric_catalog(obsdata, source_indices,
                                                                                             self.pqr0, this_tRef,
                                                                                             nCPUs=nCPUs)
                    logger.info("Catalog size: {0:d} {1:d} {2:d} {3:d}".format(len(cat),
                                                                               len(df_cat),
                                                                               len(source_indices),
                                                                               len(obsdata)))
                    if write_tmp_obsdata:
                        refcat_filename_tmp = '{0:s}/PPMPLXCatalogue_{1:0.1f}_tmp.csv'.format(outdir,
                                                                                              this_tRef.tcb.decimalyear)
                        df_cat.to_csv(refcat_filename_tmp, index=False)

                    ## return cat, df_cat, obsdata, source_indices

                '''
                if (test and (i_file >= 199)):
                    logger.info(timeRange)
                    return cat, df_cat, source_indices, obsdata
                    ## return cat, d2d_pix, obsdata, df_cat
                '''

            this_min_n_obs = np.argmin([self.min_n_obs, df_cat.n_obs.max()])
            logger.info("MINIMUM NUMBER OF EPOCHS: {0:d} {1:d} {2:d}".format(self.min_n_obs,
                                                                             this_min_n_obs,
                                                                             df_cat['n_obs'].max()))

            selection = (df_cat['n_obs'] >= this_min_n_obs) & (df_cat['dt'] > self.min_time_range_astrometry)

            argsel = np.argwhere(selection).flatten()

            logger.info("Found {} eligible sources!".format(argsel.size))

            ## Writing the reference catalog
            df_cat.loc[argsel].to_csv(refcat_filename, index=False)

            ## Writing the source indices
            df_source_indices = pd.DataFrame(data={'source_indices': source_indices})
            df_source_indices.loc[argsel].to_pickle(source_indices_filename)

            obsdata['hasRefCat'] = False
            obsdata['refCatID'] = -1
            obsdata['refCatIndex'] = -1
            obsdata['nAppearances'] = np.nan
            obsdata['refCatMag'] = np.nan

            with pd.HDFStore(all_obsdata_filename, 'w') as store:
                store.append("pqr0", pd.DataFrame(self.pqr0), index=False, append=True, complevel=None)
                for source_idx, arg in enumerate(argsel):
                    source_name = df_cat.loc[arg, 'source_name']
                    this_source_indices = source_indices[arg]

                    obsdata.loc[this_source_indices, 'hasRefCat'] = True
                    obsdata.loc[this_source_indices, 'refCatID'] = source_idx
                    obsdata.loc[this_source_indices, 'refCatIndex'] = source_idx
                    obsdata.loc[this_source_indices, 'nAppearances'] = df_cat.loc[arg, 'n_obs']
                    obsdata.loc[this_source_indices, 'refCatMag'] = df_cat.loc[arg, 'm']

                    store.append(source_name, obsdata.loc[this_source_indices].reset_index(drop=True), index=False,
                                 append=True, format='table', complevel=None, min_itemsize=64)

                    if self.rewrite_obsdata:
                        for epoch_id, group in obsdata.loc[this_source_indices].groupby('epoch_id'):
                            obsdata_by_file[epoch_id].append(group)

                    ## Drop the whole rows once they're flushed to save memory
                    obsdata.loc[this_source_indices] = obsdata.loc[this_source_indices][0:0]

            gc.collect()

            if (not self.rewrite_obsdata):
                elapsed_time = time.time() - start_time_all

                logger.info("ALL DONE! Elapsed time: {0:s}".format(timetools.convertTime(elapsed_time)))

                return all_obsdata_filename, refcat_filename
            else:
                ## Rewriting observation data
                logger.info("Writing observation data to files...")
                start_time_rewrite = time.time()

                if (not os.path.exists(obsdata_outdir)):
                    os.makedirs(obsdata_outdir)

                obsdata_filenames = []
                for i_file, resids_filename in enumerate(resids_filenames):
                    base_name = file_dict[i_file]

                    obsdata_filename = '{0:s}/{1:s}_resids.csv'.format(obsdata_outdir, base_name)

                    if (len(obsdata_by_file[i_file]) > 0):
                        pd.concat(obsdata_by_file[i_file], ignore_index=True).to_csv(obsdata_filename,
                                                                                     index=False)
                        obsdata_filenames.append(obsdata_filename)

                logger.info("Finished writing redistributed observation data into files! Elapsed time: {:s}".format(
                    timetools.convertTime(time.time() - start_time_rewrite)))

                gc.collect()

                elapsed_time = time.time() - start_time_all

                logger.info("ALL DONE! Elapsed time: {0:s}".format(timetools.convertTime(elapsed_time)))
                return all_obsdata_filename, refcat_filename, obsdata_filenames

    def _concatenate_obsdata(self, item):
        if isinstance(item, list):
            return pd.concat(item, copy=False, ignore_index=True)
        return item

    def _init_worker(self, obsdata, source_indices, pqr0, t0):
        global _obsdata
        global _source_indices
        global _pqr0
        global _t0
        _obsdata = obsdata
        _source_indices = source_indices
        _pqr0 = pqr0
        _t0 = deepcopy(t0)

    def _solveAstrometry(self, slice_input):
        df_cat_out = []
        obsdata_out = []
        source_indices_out = []
        for this_source_indices in _source_indices[slice_input]:
            this_max_n_model = self.max_n_model
            df_in = _obsdata.iloc[this_source_indices].reset_index(drop=True)[['xi', 'eta', 'time_tcb',
                                                                               'z', 'W', 'q', 'weights',
                                                                               'resXi', 'resEta']]
            df_cat, df_obs = astro.solveAstrometry(df_in, _pqr0, t0=_t0, max_n_model=-1, models=[self.max_n_model-1],
                                                   accept_max_model=True, min_dt=self.min_time_range_astrometry,
                                                   max_iter=100, update_weights=self.update_weights,
                                                   use_table_weights=self.use_table_weights)
            df_cat_out.append(df_cat)
            obsdata_out.append(df_obs)
            source_indices_out.append(this_source_indices)
        return df_cat_out, obsdata_out, source_indices_out

    def generate_astrometric_catalog(self, obsdata, source_indices, pqr0, t0, nCPUs=-1):
        if (nCPUs is None) or (nCPUs <= 0):
            nCPUs = mp.cpu_count()

        nSplit = nCPUs

        logger.info("Finding astrometric solution for {0:d} sources with {1:d} CPUs...".format(len(source_indices),
                                                                                         nSplit))
        start_time = time.time()

        delta = int(np.ceil(len(source_indices) / nSplit))
        tasks = [slice(i * delta, min((i + 1) * delta, len(source_indices)), 1) for i in range(nSplit)]

        df_refcat = []
        obsdata_out = []
        source_indices_out = []
        ## context = mp.get_context("fork")
        context = mp.get_context("forkserver")
        ## context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=nCPUs, mp_context=context,
                                 initializer=self._init_worker,
                                 initargs=(obsdata, source_indices, pqr0, t0)) as executor:
            for this_job_df_refcat, this_obsdata, this_source_indices in executor.map(self._solveAstrometry,
                                                                                    tasks):
                df_refcat.extend(this_job_df_refcat)
                obsdata_out.extend(this_obsdata)
                source_indices_out.extend(this_source_indices)

        df_refcat = pd.concat(df_refcat, ignore_index=True)

        logger.info("Entry size: {0:d} {1:d}".format(len(df_refcat), len(source_indices_out)))

        gc.collect()

        ## This part identifies duplicate sources and merge the obsdata. We do this by
        ## Finding neighbors within 5 pixels from each other, merge the obsdata of these
        ## neighboring sources, and remove the entries in the obsdata, reference catalog,
        ## and the epoch measurements. Then we run the astrometric solution once more,
        ## and add these new entries into existing obsdata list, reference catalog, and
        ## epoch measurements

        ## Find neighbors
        c_ref = SkyCoord(ra=df_refcat['ra'].values * u.deg, dec=df_refcat['dec'].values * u.deg)

        xi, eta = coords.getNormalCoordinates(c_ref, pqr0)

        X = np.vstack([(xi / acsconstants.ACS_PLATESCALE).decompose().value,
                       (eta / acsconstants.ACS_PLATESCALE).decompose().value]).T

        tree = KDTree(X, leaf_size=100)

        ## Cross-match the coordinates with themselves to find neighboring sources
        ind, dist = tree.query_radius(X, r=self.max_sep, return_distance=True)
        n_neighbors = np.array([indices.size for indices in ind])
        argsel = np.argwhere(n_neighbors > 1).flatten()

        if (argsel.size > 0):
            logger.info("Found {0:d} duplicates among {1:d} entries! Removing duplicates...".format(argsel.size,
                                                                                              xi.size))
            ## Build the list of indices to be removed, and merge duplicate obsdata
            remove_list = set()
            source_indices_to_be_merged = []
            for i, primary_index in enumerate(argsel):
                if (primary_index not in remove_list):
                    neighbor_indices = ind[primary_index]
                    ## logger.info(primary_index, neighbor_indices, source_names)
                    merged_indices = sorted(chain.from_iterable(source_indices_out[neighbor_index]
                                                                for neighbor_index in neighbor_indices))
                    source_indices_to_be_merged.append(merged_indices)
                    remove_list.update(neighbor_indices)

            ## Rebuild the obsdata, epoch measurements, and reference catalog, removing duplicate entries
            obsdata_out = [this_obsdata for i, this_obsdata in enumerate(obsdata_out) if i not in remove_list]

            source_indices_out = [this_source_indices for i, this_source_indices in enumerate(source_indices_out)
                                  if i not in remove_list]

            accept = np.ones(len(df_refcat), dtype=bool)
            accept[list(remove_list)] = False  # remove_list holds positional indices
            df_refcat = df_refcat[accept].reset_index(drop=True)

            logger.info("New entry size: {0:d} {1:d} {2:d}".format(len(df_refcat),
                                                                   len(source_indices_out),
                                                                   len(obsdata_out)))

            logger.info("Getting astrometric solution for {0:d} merged sources...".format(len(source_indices_to_be_merged)))
            ## Run the loop again to calculate the astrometric solution on the merged source indices
            n_merged = len(source_indices_to_be_merged)
            delta = int(np.ceil(n_merged / nSplit))
            tasks = [slice(i * delta, min((i + 1) * delta, n_merged), 1) for i in range(nSplit)]

            ## print("threads:", threading.active_count(), [t.name for t in threading.enumerate()])
            ## print("RSS (GB):", psutil.Process().memory_info().rss / 1e9)

            df_refcat_to_add = []
            with ProcessPoolExecutor(max_workers=nCPUs, mp_context=context,
                                     initializer=self._init_worker,
                                     initargs=(obsdata, source_indices_to_be_merged, pqr0, t0)) as executor:
                for this_job_df_refcat, this_obsdata, this_source_indices in executor.map(self._solveAstrometry,
                                                                                          tasks):
                    df_refcat_to_add.extend(this_job_df_refcat)
                    obsdata_out.extend(this_obsdata)
                    source_indices_out.extend(this_source_indices)

            ## Merge the duplicate reference catalogue into a single catalog
            df_refcat = pd.concat([df_refcat, pd.concat(df_refcat_to_add, ignore_index=True)], ignore_index=True)

            logger.info("New size of entries: {0:d} {1:d}".format(len(source_indices_out), len(df_refcat)))
        else:
            logger.info("No duplicate found!")

        pos = np.concatenate([np.asarray(s, dtype=np.intp) for s in source_indices_out])
        obsdata_out = pd.concat(obsdata_out, ignore_index=True)
        for col in obsdata_out.columns:
            obsdata.iloc[pos, obsdata.columns.get_loc(col)] = obsdata_out[col].to_numpy()

        logger.info("Flushing out...")
        del obsdata_out
        gc.collect()

        ## Add coordinates in the reference WCS frame
        df_refcat['x'], df_refcat['y'] = self.wcsRef.wcs_world2pix(df_refcat['ra'].values * u.deg,
                                                                   df_refcat['dec'].values * u.deg, 1)

        df_refcat['pm_x'] = (-df_refcat['pmra'].values * u.mas / u.yr / acsconstants.ACS_PLATESCALE).to_value(u.pix / u.yr)
        df_refcat['pm_y'] = (df_refcat['pmdec'].values * u.mas / u.yr / acsconstants.ACS_PLATESCALE).to_value(u.pix / u.yr)

        ## Add more reason for a star to be unusable due to its high RMS
        median_rms = df_refcat.loc[df_refcat['rms'] > 0, 'rms'].median()
        unusable = (df_refcat['rms'] / median_rms) > 3.0
        df_refcat.loc[unusable, 'problem'] = astro.RMS_TOO_LARGE
        df_refcat.loc[unusable, 'usable'] = False

        logger.info("DONE! Elapsed time: {0:s}".format(timetools.convertTime(time.time() - start_time)))
        return SkyCoord(ra=df_refcat[astro.PARAM_NAMES[0]].values * u.deg,
                        dec=df_refcat[astro.PARAM_NAMES[1]].values * u.deg,
                        pm_ra_cosdec=df_refcat[astro.PARAM_NAMES[2]].values * (u.mas / u.yr),
                        pm_dec=df_refcat[astro.PARAM_NAMES[3]].values * (u.mas / u.yr),
                        obstime=Time(df_refcat['ref_epoch'].values, format='decimalyear', scale='tcb'),
                        distance=1.0e+9 * u.pc, frame='icrs'), df_refcat, obsdata, source_indices_out

    def _match_and_remove_duplicates(self, idx, d2d_pix):
        ## Select matching sources
        matches = d2d_pix < self.max_sep

        values, counts = np.unique(idx[matches], return_inverse=False, return_counts=True)

        duplicates = values[counts > 1]

        for duplicate in duplicates:
            indices = np.argwhere(idx == duplicate).flatten()

            best_match_indices = indices[np.argmin(d2d_pix[indices])]

            indices = [index for index in indices if index != best_match_indices]
            matches[indices] = False

        return matches


'''
        timeBinFilename = '{0:s}/time_bins.csv'.format(outDir)

        df_fitResults = reader.readFitResults(fitSummaryTableFilenames, pOrder)

        if (not os.path.exists(timeBinFilename)):
            df_fitResults['i']   = [rootname.replace('_flc', '')[0] for rootname in df_fitResults['rootname']]
            df_fitResults['ppp'] = [rootname.replace('_flc', '')[1:4] for rootname in df_fitResults['rootname']]
            df_fitResults['ss']  = [rootname.replace('_flc', '')[4:6] for rootname in df_fitResults['rootname']]
            df_fitResults['oo']  = [rootname.replace('_flc', '')[6:8] for rootname in df_fitResults['rootname']]
            df_fitResults['t']   = [rootname.replace('_flc', '')[8] for rootname in df_fitResults['rootname']]

            tBins = []
            tMins = []
            tMaxs = []

            nImages = 0
            for ppp in df_fitResults.loc[df_fitResults['chip'] == 1, ['ppp']].value_counts().sort_index().index:
                ppp = ppp[0]

                for ss in df_fitResults.loc[
                    (df_fitResults['chip'] == 1) & (df_fitResults['ppp'] == ppp), ['ss']].value_counts().sort_index().index:
                    ss = ss[0]

                    selected_time = df_fitResults.loc[
                        (df_fitResults['chip'] == 1) & (df_fitResults['ppp'] == ppp) & (df_fitResults['ss'] == ss), ['time']]

                    tMin = selected_time.min().values[0]
                    tMax = selected_time.max().values[0]
                    dt = (tMax - tMin) * 365.25 * 24 * u.hour

                    tMins.append(tMin)
                    tMaxs.append(tMax)

                    nImages += selected_time.size

                    logger.info(ppp, ss, selected_time.size, selected_time.min().values, selected_time.max().values, dt)
                logger.info()

            tMins = np.sort(np.array(tMins))
            tMaxs = np.sort(np.array(tMaxs))

            tBins = np.hstack([tMins, tMaxs[-1] + 1.0 / 365.25])

            logger.info("TOTAL_NUMBER_OF_IMAGES:", nImages)
            logger.info("NUMBER_OF_TIME_BINS:", tBins.size)

            df_timeBins = pd.DataFrame(
                data={'epochID': np.arange(0, tBins.size - 1, dtype=int), 'tMin': tBins[0:-1], 'tMax': tBins[1:]})

            df_timeBins.to_csv('{0:s}/time_bins.csv'.format(outDir))
        else:
            df_timeBins = pd.read_csv(timeBinFilename)

            tMins = df_timeBins['tMin'].values
            tMaxs = df_timeBins['tMax'].values[-1]

            tBins = np.hstack([tMins, tMaxs + 1.0 / 365.25])

        df_fitResults['epochID'] = np.digitize(df_fitResults['time'].values, tBins, right=False) - 1


        nFiles = len(residsFilenames)

        logger.info("NUMBER OF FILES:", nFiles)

        startTimeAll = time.time()

        nWrite = 10000

        names = []
        catalog = None
        obsdata = []
        nObsData = []
        nEpochs = []
        deltaT   = []
        epochIDs = []

        fileDone = []

        ## TODO: This part need to be re-written once all is done
        fileDoneFilename = '{0:s}/fileDone.csv'.format(outDir)
        if os.path.exists(fileDoneFilename):
            df_fileDone = pd.read_csv(fileDoneFilename)
            fileDone = df_fileDone['rootname'].values.tolist()

        nObsDataFilename = '{0:s}/nObsData.csv'.format(outDir)
        if os.path.exists(nObsDataFilename):
            df_nObs = pd.read_csv(nObsDataFilename)

            names    = df_nObs['sourceID']
            catalog  = SkyCoord(ra=df_nObs['alpha'].values * u.deg, dec=df_nObs['delta'].values * u.deg,
                                pm_ra_cosdec=df_nObs['pm_ra'].values * u.mas / u.yr,
                                pm_dec=df_nObs['pm_dec'].values * u.mas / u.yr,
                                obstime=Time(df_nObs['epoch'].values, format='jyear', scale='tcb'),
                                distance=1, frame='icrs')
            nObsData = df_nObs['nObs'].values.tolist()
            nEpochs  = df_nObs['nEpochs'].values.tolist()
            deltaT   = df_nObs['dT'].values.tolist()

        obsdataFilenameAll = '{0:s}/allSources_individualObservations.h5'.format(outDir)

        nRowsTotal   = 0
        thisFileDone = []
        iterate      = range(nFiles)
        tMin, tMax   = +np.inf, -np.inf
        for i in iterate:
            startTime = time.time()

            residsFile = residsFilenames[i]

            rootname = os.path.basename(residsFile).split('_')[0]

            df_coeffs = df_fitResults[(df_fitResults['rootname'].str.contains(rootname))]

            tObs     = Time(df_coeffs['time'].values[0], format='decimalyear', scale='ut1')
            tExp     = df_coeffs['tExp'].values[0]
            vaFactor = df_coeffs['vaFactor'].values[0]
            nStars   = df_coeffs['nStars'].values[0]
            epochID  = df_coeffs['epochID'].values[0]
            posTarg1 = df_coeffs['posTarg1'].values[0]
            posTarg2 = df_coeffs['posTarg2'].values[0]
            posTarg  = np.sqrt(posTarg1**2 + posTarg2**2)

            process = (tExp > self.min_t_exp) and (nStars > self.min_n_stars) and (posTarg <= self.max_pos_targs)

            logger.info(i, os.path.basename(residsFile), rootname, epochID, tExp, nStars, posTarg, "PROCESS:", process, end='')

            if process:
                done = False

                if (rootname in fileDone):
                    done = True

                logger.info(" DONE:", done, end='')

                if (not done):
                    logger.info('.')
                    logger.info("Processing {0:s}... ".format(rootname), end='')
                    if (tObs.tcb.jyear < tMin):
                        tMin = tObs.tcb.jyear
                    if (tObs.tcb.jyear > tMax):
                        tMax = tObs.tcb.jyear

                    timeRange = tMax - tMin

                    df_resids = pd.read_csv(residsFile)

                    df_resids['time_tcb'] = tObs.tcb.jyear
                    df_resids['vaFactor'] = vaFactor
                    df_resids['rootname'] = rootname
                    df_resids['epochID']  = epochID

                    xi  = df_resids['xi'].values  * df_resids['vaFactor'].values
                    eta = df_resids['eta'].values * df_resids['vaFactor'].values

                    argsel = np.argwhere(
                        ~np.isnan(xi) & ~np.isnan(eta) & (df_resids['q'] > self.qMin) & (df_resids['q'] <= self.qMax)).flatten()

                    ## c = coords.getCelestialCoordinatesFromNormalCoordinates(xi[argsel], eta[argsel], self.c0, frame='icrs')
                    alpha, delta = self.wcsRef.wcs_pix2world(xi[argsel], eta[argsel], 1)

                    c = SkyCoord(ra=alpha * u.deg, dec=delta * u.deg, frame='icrs')

                    sourceIDs = list(df_resids.iloc[argsel]['sourceID'])
                    obstime   = df_resids.iloc[argsel]['time_tcb'].values

                    ## Once we get the list of sourceIDs we want and their corresponding indices, we drop the sourceID column to save space
                    df_resids = df_resids.drop(columns=['sourceID'])

                    ## Populate the reference catalog, names list, and observation data with the data from the first plate
                    if (len(names) <= 0):
                        names    = deepcopy(sourceIDs)
                        catalog  = SkyCoord(ra=c.ra, dec=c.dec, pm_ra_cosdec=np.zeros_like(c.ra.value) * u.mas / u.yr,
                                            pm_dec=np.zeros_like(c.dec.value) * u.mas / u.yr,
                                            obstime=Time(obstime, format='jyear', scale='tcb'),
                                            distance=1, frame='icrs')
                        obsdata  = [pd.DataFrame([df_resids.iloc[index]]) for index in argsel]
                        nObsData = np.ones(len(sourceIDs), dtype=int).tolist()
                        nEpochs  = np.ones(len(sourceIDs), dtype=int).tolist()
                        deltaT   = np.zeros(len(sourceIDs), dtype=float).tolist()
                        epochIDs = np.full((len(sourceIDs), 1), epochID, dtype=int).tolist()
                    else:
                        catalog_obs = catalog.apply_space_motion(tObs)

                        ## Now we do cross-matching
                        idx, d2d, _ = c.match_to_catalog_sky(catalog_obs)

                        d2d_pix = (d2d / acsconstants.ACS_PLATESCALE).decompose()

                        ## Select matching sources
                        matches = d2d_pix < self.max_sep

                        ra_new   = []
                        dec_new  = []
                        time_new = []

                        ## Cycle over the rows, matches, and the indices of the reference catalog
                        for ii, (index, match, matchIdx) in enumerate(zip(argsel, matches, idx)):
                            ## Grab the corresponding row
                            row = pd.DataFrame([df_resids.iloc[index]])

                            ## If it's a match, add to the reference catalog and the observation data
                            if match:
                                ## Concatenate the new row to the corresponding matching row(s).
                                obsdata[matchIdx] = pd.concat([obsdata[matchIdx], row], ignore_index=True)
                                obsdata[matchIdx].reset_index()

                                deltaT[matchIdx] = (obsdata[matchIdx]['time_tcb'].max() -
                                                    obsdata[matchIdx]['time_tcb'].min())

                                nObsData[matchIdx] = len(obsdata[matchIdx])

                                ## Extend the list here so as not introduce a NoneType later
                                epochIDs[matchIdx].extend(obsdata[matchIdx].epochID.unique())

                                epochIDs[matchIdx] = list(set(epochIDs[matchIdx]))

                                nEpochs[matchIdx] = len(epochIDs[matchIdx])

                            ## Otherwise this is a new observation and create a new entry for this observation
                            else:
                                names.append(sourceIDs[ii]) ## Append the source Id to the list of names
                                obsdata.append(row)         ## Append the row to list of dataframe
                                nObsData.append(1)
                                nEpochs.append(1)
                                epochIDs.append([epochID])
                                deltaT.append(0.0)

                                ra_new.append(c[ii].ra.deg)
                                dec_new.append(c[ii].dec.deg)
                                time_new.append(tObs.tcb.jyear)

                        ra_new   = np.array(ra_new)
                        dec_new  = np.array(dec_new)
                        time_new = np.array(time_new)

                        ## Update the catalogs coordinates
                        ## catalog = coordinates.concatenate([catalog, new_catalog])
                        catalog = self._concatenateCatalogues(catalog,
                                                              SkyCoord(ra=ra_new * u.deg, dec=dec_new * u.deg,
                                                                       pm_ra_cosdec=np.zeros_like(ra_new) * u.mas / u.yr,
                                                                       pm_dec=np.zeros_like(dec_new) * u.mas / u.yr,
                                                                       obstime=Time(time_new, format='jyear', scale='tcb'),
                                                                       distance=1, frame='icrs'))

                    nRowsTotal += xi.size

                    calculatePM = False
                    if (timeRange > 2.0):
                        calculatePM = True
                        tMin, tMax  = +np.inf, -np.inf

                    catalog = self._generateNewCatalog(catalog, obsdata, np.array(nObsData), np.array(deltaT),
                                                       calculate_proper_motion=calculatePM)
                    names   = astro.generateSourceID(catalog)

                    logger.info(len(names), len(catalog), len(obsdata), len(deltaT), nRowsTotal,
                          "{0:0.6f}".format(timeRange), end='')

                    thisFileDone.append(rootname)

                    elapsedTime = time.time() - startTime

                    logger.info(" DONE PROCESSING {0:s}! Elapsed time: {1:s}".format(rootname, convertTime(elapsedTime)))
                else:
                    logger.info(". File has been worked out. Skipping file...")
            else:
                logger.info(".")

            if ((((i % nWrite) == 0) and (i > 0)) or (i == iterate[-1])):
                if ((len(names) > 0) and (len(obsdata) > 0)):
                    logger.info("Writing observation data and flushing out the dictionary...")

                    startTimeFlush = time.time()

                    argsel = np.argwhere(np.array(nObsData) >= self.min_n_obs).flatten()

                    logger.info("NUMBER OF SOURCES SO FAR (SELECTED):", len(nEpochs), len(argsel))

                    mode = 'w'

                    if os.path.exists(obsdataFilenameAll):
                        mode = 'a'

                    store = pd.HDFStore(obsdataFilenameAll, mode)

                    ## selectionIndex = np.argwhere(np.array(nObsData) >= self.min_n_obs).flatten()
                    ## for index, (name, df) in enumerate(zip(names, obsdata)):

                    for index in argsel:
                        name = names[index]

                        ## Don't use name for now because there might be duplicate sources sharing the same name.
                        ## Use their indices for now.
                        ## TODO: Figure out a way to solve it.
                        store.append('{0:d}'.format(index), obsdata[index], index=False, append=True, format='table', complevel=None)

                        ## Drop the whole rows once they're flushed to save memory, but keep the dataframe header so later
                        ## we can load them with new rows
                        obsdata[index] = obsdata[index][0:0]

                    store.close()

                    ## Expand the list of files done after the collected data have been flushed
                    fileDone.extend(thisFileDone)

                    thisFileDone.clear()

                    ## Writing the number of observations for individual sources
                    df_nObs = pd.DataFrame.from_dict({'sourceID': names,
                                                      'alpha': catalog.ra.value,
                                                      'delta': catalog.dec.value,
                                                      'pm_ra': catalog.pm_ra_cosdec.value,
                                                      'pm_dec': catalog.pm_dec.value,
                                                      'epoch': catalog.obstime.tcb.jyear,
                                                      'nObs': nObsData, 'nEpochs': nEpochs, 'dT': deltaT})
                    df_nObs.to_csv(nObsDataFilename, index=False)

                    df_fileDone = pd.DataFrame.from_dict({'rootname': fileDone})
                    df_fileDone.to_csv(fileDoneFilename, index=False)

                    gc.collect()

                    elapsedTime = time.time() - startTimeFlush
                    logger.info("DONE FLUSHING! Elapsed time:", convertTime(elapsedTime))


        elapsedTime = time.time() - startTimeAll

        logger.info("ALL DONE! Elapsed time:", convertTime(elapsedTime))

        return obsdataFilenameAll, nObsDataFilename

    def calculateAstrometricSolutions(self, obsdataFilename, nObsDataFilename, refPix_x=None, refPix_y=None,
                                      maxNModel=2, nIter=20, minNEpoch=None, minNObs=None, minDT=None,
                                      nSigmaThreshold=None, tRef=None, outDir='./', imageDir=None, reOrientFrame=True,
                                      nPrint=10000, acceptMaximalSolution=False):

        if (tRef is not None):
            self.tRef = deepcopy(tRef)

        properMotionFilename = '{0:s}/PPMPLXCatalogue_tRef{1:0.1f}.csv'.format(outDir, self.tRef.tcb.decimalyear)

        if (not os.path.exists(properMotionFilename)):
            triu_indices = []
            for model in range(maxNModel):
                triu_indices.append(np.triu_indices(N_PARAMS[model]))

            triu_indices_all = np.triu_indices(N_PARAMS[-1])

            df_nObs = pd.read_csv(nObsDataFilename)

            df_nObs[['nObs', 'nEpochs']].describe()

            if (minDT is not None):
                self.min_t_range = minDT

            if (minNEpoch is not None):
                self.min_n_epoch = minNEpoch

            selection = (df_nObs['nEpochs'] >= self.min_n_epoch) & (df_nObs['dT'] >= self.min_t_range)

            if (minNObs is not None):
                self.min_n_obs = minNObs

                selection = (df_nObs['nObs'] >= self.min_n_obs) & (df_nObs['dT'] >= self.min_t_range)

            if (nSigmaThreshold is not None) and hasattr(nSigmaThreshold, '__iter__'):
                self.n_sigma_threshold    = deepcopy(nSigmaThreshold)
                self.n_sigma_threshold[0] = 0.0

            if (tRef is not None):
                self.tRef = deepcopy(tRef)

            logger.info("SELECTED {0:d} SOURCES!".format(selection[selection].shape[0]))
            logger.info("P_VALUE THRESHOLD FOR MODEL SELECTION:", self.n_sigma_threshold, "SIGMA")

            columns = ['sourceID', 'tMin', 'tMax', 'nObs', 'nEpoch', 'meanMag', 'medianQ', 'bestModel', 'LR', 'pVal',
                       'nSigma', 'pMD', 'rms', 'nEff', 'xi0', 'eta0', 'pm_xi', 'pm_eta', 'parallax']

            N_COVS = 0
            for i in range(N_PARAMS[-1]):
                for j in range(i, N_PARAMS[-1]):
                    N_COVS += 1
                    columns.append('cov_{0:d}{1:d}'.format(i, j))

            storeIn = pd.HDFStore(obsdataFilename, 'r')

            selectionIndices = np.argwhere(selection[selection])

            data = []

            startTimeAll = time.time()

            ## for i, sourceID in enumerate(df_nObs[selection]['sourceID'].values):
            ##     if (sourceID in storeIn):
            for i, index in enumerate(selectionIndices.flatten()):
                indexText = '{0:d}'.format(index)
                if (indexText in storeIn):
                    df = storeIn[indexText]

                    sourceID = df_nObs.iloc[index]['sourceID']

                    refCatID = df['refCatID'].iloc[0]

                    nEpochs = df['epochID'].unique().size

                    xi  = (df['xi'] * df['vaFactor']).values
                    eta = (df['eta'] * df['vaFactor']).values
                    t   = Time(df['time_tcb'].values, format='decimalyear', scale='tcb')

                    weights_init = np.repeat(df['weights'].values, 2)

                    weights_init[np.isnan(weights_init)] = 0.0

                    if (0.5 * np.nansum(weights_init) < MIN_N_OBS):
                        weights_init = np.repeat(np.ones_like(xi), 2)

                    nObs = t.size

                    ## logger.info(i, sourceID, refCatID, nEpochs, nObs)

                    if (maxNModel > 2) and (imageDir is not None):
                        rootnames = df['rootname']

                        sptFilenames = ['{0:s}/mastDownload/HST/{1:s}/{1:s}_spt.fits'.format(imageDir, rootname) for
                                        rootname in rootnames]
                        flcFilenames = ['{0:s}/mastDownload/HST/{1:s}/{1:s}_flc.fits'.format(imageDir, rootname) for
                                        rootname in rootnames]

                        pv, tObs = astro.getHSTPosVelTime(sptFilenames, flcFilenames)

                        X = astro.getAstrometricModels(tObs, self.tRef, maxNModel=maxNModel, pqr0=self.pqr0, pv=pv)

                    else:
                        X = astro.getAstrometricModels(t, self.tRef, maxNModel=maxNModel, pqr0=self.pqr0)

                    y = np.zeros((2 * nObs, 1))

                    y[0::2, 0] = xi
                    y[1::2, 0] = eta

                    chiSq = np.zeros(maxNModel)
                    lnLL = np.zeros(maxNModel)
                    LR = np.zeros(maxNModel)
                    lnPMD = np.zeros(maxNModel)
                    pVal = np.zeros(maxNModel)
                    nSigma = np.zeros(maxNModel)
                    nuEff  = np.zeros(maxNModel)
                    prevNPars = 0
                    prevLnLL = -np.inf
                    lnPSum = -np.inf
                    solutions = []
                    covs = []
                    rms = []
                    nEff = []
                    for model in range(maxNModel):
                        astro_solution, weights, res = astro.solveAstrometry(X[model], y, weights_init, nIter=nIter)

                        W = sparse.diags(weights)

                        solutions.append(astro_solution)

                        XTWX = X[model].T @ W @ X[model]

                        try:
                            XTWXInv =  linalg.inv(XTWX)

                            H = X[model] @ XTWXInv @ X[model].T @ W

                            nuEff[model] = np.nansum(weights) - np.trace(H)

                            mse = (res.T @ W @ res)[0, 0] / np.sum(weights)

                            covs.append(mse * XTWXInv)

                            rms.append(np.sqrt(mse))
                        except np.linalg.LinAlgError:
                            logger.info("LINEAR ALGEBRA ERROR: SINGULAR MATRIX")

                            nuEff[model] = np.nansum(weights) - X[model].shape[1]

                            covs.append(np.diag(np.full(X[model].shape[1], np.inf)))
                            rms.append(np.inf)

                        nEff.append(0.5 * np.nansum(weights))

                        resStdDev = np.sqrt(np.nansum(weights * res**2) / np.nansum(weights) / nuEff[model])

                        ## covs.append(list(cov[triu_indices[model]].flatten()))

                        chiSq[model] = stat.getChiSq(res, weights, np.ones_like(weights))
                        lnLL[model]  = stat.getLnLL(res, weights)

                        ## logger.info(X[model].shape, weights.shape, np.nansum(weights), resStdDev, np.sqrt(mse), mse, chiSq[model], np.nansum(res**2), np.nansum(weights), np.trace(H), nuEff[model], chiSq[model] / nuEff[model])

                        lnPMD[model] = stat.getLnPMD(N_PARAMS[model], res, LOG_PM[model], weights=weights)

                        LR[model] = -2.0 * (prevLnLL - lnLL[model])

                        pVal[model] = stats.chi2.sf(LR[model], N_PARAMS[model] - prevNPars)

                        nSigma[model] = stats.norm.ppf(1.0 - 0.5 * pVal[model])

                        if acceptMaximalSolution:
                            if np.isfinite(rms[model]):
                                bestModel = model
                        elif (nSigma[model] > self.n_sigma_threshold[model]):
                            bestModel = model

                        ## logger.info(model, astro_solution, np.sqrt(np.nanmean(res**2)), lnLL[model], LR[model], pVal[model], nSigma[model], lnPMD[model])

                        lnPSum = stat.addLnProb(lnPSum, lnPMD[model])

                        prevLnLL = lnLL[model]
                        prevNPars = N_PARAMS[model]

                    pMD = np.exp(lnPMD - lnPSum)

                    ## bestModel = np.argmax(lnPMD)

                    bestSolution = np.zeros(N_PARAMS[-1])
                    bestSolution[0:solutions[bestModel].size] = solutions[bestModel]

                    bestCov = np.zeros((N_PARAMS[-1], N_PARAMS[-1]))

                    bestCov[triu_indices[bestModel]] = covs[bestModel][triu_indices[bestModel]]

                    bestCov = bestCov[triu_indices_all].flatten()

                    bestRMS = rms[bestModel]

                    bestNEff = nEff[bestModel]

                    bestChiSq    = chiSq[bestModel]
                    bestRedChiSq = chiSq[bestModel] / nuEff[bestModel]

                    ## logger.info("BEST_MODEL:", bestModel, nSigma[bestModel], pMD[bestModel], bestSolution)
                    ## logger.info(bestSolution.shape, bestCov.shape)

                    tMin = df['time_tcb'].min()
                    tMax = df['time_tcb'].max()

                    df['flux'] = 10.00 ** (-0.4 * df['W'])

                    meanMag = -2.5 * np.log10(df['flux'].mean())
                    medianQ = df['q'].median()

                    dataLine = [sourceID, tMin, tMax, nObs, nEpochs, meanMag, medianQ, bestModel + 1, LR[bestModel],
                                pVal[bestModel], nSigma[bestModel], pMD[bestModel], bestRMS, bestNEff]
                    dataLine.extend(list(bestSolution))
                    dataLine.extend(list(bestCov))

                    data.append(dataLine)

                if ((((i+1) % nPrint) == 0) and (i > 0)):
                    elapsedTime = time.time() - startTimeAll
                    logger.info("DONE PROCESSING {0:d} SOURCES! ELAPSED TIME: {1:s}".format(i + 1, timetools.convertTime(elapsedTime)))


            storeIn.close()

            df_ppm = pd.DataFrame(data, columns=columns)

            df_ppm = df_ppm.sort_values(by='xi0', ascending=True, ignore_index=True)

            df_ppm.to_csv(properMotionFilename, index=False, mode='w')

            elapsedTime = time.time() - startTimeAll

            logger.info("ALL DONE! Elapsed time:", timetools.convertTime(elapsedTime))
        else:
            logger.info("PROPER MOTION CATALOGUE EXISTS ALREADY!")

        df_ppm = pd.read_csv(properMotionFilename)

        df_new = pd.DataFrame(columns=['m', 'x', 'y', 'pm_x', 'pm_y'])

        df_new['m']    = df_ppm['meanMag']
        df_new['x']    = df_ppm['xi0']
        df_new['y']    = df_ppm['eta0']
        df_new['pm_x'] = df_ppm['pm_xi']
        df_new['pm_y'] = df_ppm['pm_eta']

        propMotionFilenameGDR3 = '{0:s}/PPMPLXCatalogue_tRef{1:0.1f}_GDR3Corr.txt'.format(outDir,
                                                                                          self.tRef.tcb.decimalyear)

        if reOrientFrame:
            if (not os.path.exists(propMotionFilenameGDR3)):
                from astroquery.gaia import Gaia

                logger.info("RE-ORIENTING CELESTIAL FRAME USING GAIA DR3 STARS...")
                logger.info("QUERYING THE CATALOGUE...")
                Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
                Gaia.ROW_LIMIT = -1

                g = Gaia.query_object_async(coordinate=self.c0, width=WIDTH, height=HEIGHT)

                gaia_selection = (g['ruwe'] >= MIN_RUWE) & (g['ruwe'] <= MAX_RUWE)

                g = g[gaia_selection]

                logger.info("FOUND {0:d} GAIA SOURCES!".format(len(g)))

                gdr3_id = np.array(['GDR3_{0:d}'.format(sourceID) for sourceID in g['source_id']], dtype=str)

                c_gdr3 = SkyCoord(ra=g['ra'].value * u.deg, dec=g['dec'].value * u.deg,
                                  pm_ra_cosdec=g['pmra'].value * u.mas / u.yr, pm_dec=g['pmdec'].value * u.mas / u.yr,
                                  obstime=Time(g['ref_epoch'].value, format='decimalyear', scale='tcb'))

                logger.info("GETTING THE SHIFT AND ROTATION MATRIX...")

                xi0_gdr3, eta0_gdr3 = coords.getNormalCoordinates(c_gdr3, coords.getNormalTriad(self.c0))

                xi0_gdr3_pix  = (xi0_gdr3 / acsconstants.ACS_PLATESCALE).decompose().value
                eta0_gdr3_pix = (eta0_gdr3 / acsconstants.ACS_PLATESCALE).decompose().value

                gdr3Sources = df_ppm['sourceID'].str.contains('GDR3')

                df_ppm['xi0_gdr3'] = np.nan
                df_ppm['eta0_gdr3'] = np.nan

                hasGDR3_indices_original = np.argwhere(gdr3Sources).flatten()

                if (hasGDR3_indices_original.size > 0):
                    hasGDR3_indices = []
                    foundIndices = []
                    for index in hasGDR3_indices_original:
                        sourceID = df_ppm.iloc[index]['sourceID']
                        matchIndex = np.argwhere(gdr3_id == sourceID).flatten()[0]
                        bestModel = df_ppm.iloc[index]['bestModel']

                        if (not matchIndex in foundIndices):
                            if (bestModel < 3):
                                logger.info(index, sourceID, matchIndex, gdr3_id[matchIndex], df_ppm.iloc[index]['xi0'],
                                      xi0_gdr3_pix[matchIndex], df_ppm.iloc[index]['eta0'], eta0_gdr3_pix[matchIndex])

                                df_ppm.at[index, 'xi0_gdr3']  = xi0_gdr3_pix[matchIndex]
                                df_ppm.at[index, 'eta0_gdr3'] = eta0_gdr3_pix[matchIndex]

                                hasGDR3_indices.append(index)
                            foundIndices.append(matchIndex)
                else:
                    gdr3_id = np.array(['GDR3_{0:d}'.format(sourceID) for sourceID in g['source_id']], dtype=str)

                    xi0_pix  = (df_ppm['xi0'].values * u.pix * acsconstants.ACS_PLATESCALE).decompose()
                    eta0_pix = (df_ppm['eta0'].values * u.pix * acsconstants.ACS_PLATESCALE).decompose()

                    idx, sep, _ = coords.getCelestialCoordinatesFromNormalCoordinates(xi0_pix, eta0_pix, self.c0).match_to_catalog_sky(c_gdr3)

                    ## c_refCat.match_to_catalog_sky(c_gdr3)

                    sep_pix = sep.to(u.mas) / acsconstants.ACS_PLATESCALE

                    selection_gdr3 = sep_pix < 3.0 * u.pix

                    hasGDR3_indices = np.argwhere(selection_gdr3).flatten()

                    df_ppm.loc[hasGDR3_indices, 'sourceID']  = gdr3_id[idx[selection_gdr3]]
                    df_ppm.loc[hasGDR3_indices, 'xi0_gdr3']  = xi0_gdr3_pix[idx[selection_gdr3]]
                    df_ppm.loc[hasGDR3_indices, 'eta0_gdr3'] = eta0_gdr3_pix[idx[selection_gdr3]]

                    nMatch = selection_gdr3[selection_gdr3].size

                    logger.info("Found {0:d} GDR3 matches!".format(nMatch))

                hasGDR3_indices = np.array(hasGDR3_indices)

                xi0, eta0 = df_ppm.iloc[hasGDR3_indices]['xi0'], df_ppm.iloc[hasGDR3_indices]['eta0']
                xi0_gdr3, eta0_gdr3 = df_ppm.iloc[hasGDR3_indices]['xi0_gdr3'], df_ppm.iloc[hasGDR3_indices]['eta0_gdr3']

                X, scaler       = sip.buildModel(xi0, eta0, 1)
                XAll, scalerAll = sip.buildModel(df_ppm['xi0'], df_ppm['eta0'], 1)

                for i in range(acsconstants.NAXIS):
                    if (i == 0):
                        y = xi0_gdr3
                    elif (i == 1):
                        y = eta0_gdr3

                    self.reg.fit(X, y)

                    logger.info(self.reg.coef_)

                    new_coords = self.reg.predict(XAll)
                    new_pm = df_ppm['pm_xi'] * self.reg.coef_[1] + df_ppm['pm_eta'] * self.reg.coef_[2]

                    if ((refPix_x is not None) and (refPix_y is not None)):
                        ## Add 1 because in pixel space, coordinates starts from 1, NOT 0!
                        if (i == 0):
                            df_new['x']    = refPix_x - new_coords + 1.0
                            df_new['pm_x'] = -new_pm
                        elif (i == 1):
                            df_new['y']    = refPix_y + new_coords + 1.0
                            df_new['pm_y'] = new_pm
                    else:
                        if (i == 0):
                            df_new['x']    = new_coords
                            df_new['pm_x'] = new_pm
                        elif (i == 1):
                            df_new['y']    = new_coords
                            df_new['pm_y'] = new_pm

                logger.info("CELESTIAL FRAME ALREADY RE-ORIENTED USING GAIA DR3 STARS!")

        else:
            propMotionFilenameGDR3 = '{0:s}/PPMPLXCatalogue_tRef{1:0.1f}_noGDR3Corr.txt'.format(outDir,
                                                                                                self.tRef.tcb.decimalyear)
        if (not os.path.exists(propMotionFilenameGDR3)):
            df_new.index += 1

            df_new.to_csv(propMotionFilenameGDR3, sep=' ', header=False, index=True)

        return properMotionFilename, propMotionFilenameGDR3


    def _getMedianMeasurements(self, df):
        xi   = np.nanmedian((df['xi']  * df['vaFactor']).values)
        eta  = np.nanmedian((df['eta'] * df['vaFactor']).values)

        alpha, delta = self.wcsRef.wcs_pix2world(xi, eta, 1)

        return alpha, delta, df['time_tcb'].median()

    def _generateNewCatalog(self, catalog, obsdata, nObs, dt, calculate_proper_motion=True, median=True):
        alpha  = catalog.ra.value
        delta  = catalog.dec.value
        pm_ra  = catalog.pm_ra_cosdec.value
        pm_dec = catalog.pm_dec.value
        pm     = np.sqrt(pm_ra ** 2 + pm_dec ** 2)
        time   = catalog.obstime.tcb.decimalyear

        if calculate_proper_motion:
            process1 = (nObs >= self.min_n_obs) & (dt >= self.min_t_range)
            indices1 = np.argwhere(process1).flatten()

            process2 = ~process1 & (nObs > 1)
            indices2 = np.argwhere(process2).flatten()

            for index in indices1:
                xi  = (obsdata[index]['xi'] * obsdata[index]['vaFactor']).values
                eta = (obsdata[index]['eta'] * obsdata[index]['vaFactor']).values
                t   = Time(obsdata[index]['time_tcb'].values, format='decimalyear', scale='tcb')

                thisTRef = Time(obsdata[index]['time_tcb'].median(), format='decimalyear', scale='tcb')

                X = astro.getAstrometricModels(t, thisTRef, maxNModel=2, pqr0=self.pqr0)[1]
                y = np.zeros((X.shape[0], 1))

                y[0::2, 0] = xi
                y[1::2, 0] = eta

                w = np.repeat(obsdata[index]['weights'].values, 2)

                if 0.5 * np.nansum(w) < self.min_n_obs:
                    w = np.ones_like(w)

                astro_solution, _, _ = astro.solveAstrometry(X, y, w, nIter=5)

                alpha[index], delta[index]  = self.wcsRef.wcs_pix2world(astro_solution[0], astro_solution[1], 1)
                pm_ra[index], pm_dec[index] = -astro_solution[2] * acsconstants.ACS_PLATESCALE.value, astro_solution[
                    3] * acsconstants.ACS_PLATESCALE.value
                time[index] = thisTRef.tcb.decimalyear

            for index in indices2:
                alpha[index], delta[index], time[index] = self._getMedianMeasurements(obsdata[index])
        elif median:
            for index in np.argwhere((nObs > 1) & (pm <= 0)).flatten():
                alpha[index], delta[index], time[index] = self._getMedianMeasurements(obsdata[index])
        else:
            for index in np.argwhere((nObs > 1) & (pm <= 0)).flatten():
                xi  = np.nanmean(obsdata[index]['xi'].values  * obsdata[index]['vaFactor'].values)
                eta = np.nanmean(obsdata[index]['eta'].values * obsdata[index]['vaFactor'].values)

                alpha[index], delta[index] = self.wcsRef.wcs_pix2world(xi, eta, 1)
                time[index] = np.nanmean(obsdata[index]['time_tcb'])

        return SkyCoord(ra=alpha * u.deg, dec=delta * u.deg, pm_ra_cosdec=pm_ra * u.mas / u.yr,
                        pm_dec=pm_dec * u.mas / u.yr, obstime=Time(time, format='decimalyear', scale='tcb'), distance=1,
                        frame='icrs')

class CrossMatcher:
    def __init__(self, referenceCatalog, referenceWCS, tRef0, max_sep=None):
        self.refCat  = deepcopy(referenceCatalog)
        self.wcsRef  = deepcopy(referenceWCS)
        self.tRef0   = deepcopy(tRef0)
        self.max_sep = 1.0 * u.pix

        ## Now we take the normal triad pqr_0 of the reference coordinate
        self.pqr0 = coords.getNormalTriad(SkyCoord(ra=self.wcsRef.wcs.crval[0] * u.deg,
                                                   dec=self.wcsRef.wcs.crval[1] * u.deg, frame='icrs'))

        if (max_sep is not None):
            self.max_sep = max_sep

    def crossMatch(self, hst1passFiles, imageFilenames, outDir='./'):
        for i, (hst1passFile, imageFilename) in enumerate(zip(hst1passFiles, imageFilenames)):
            logger.info(i, os.path.basename(hst1passFile))

            hduList = fits.open(imageFilename)

            baseFilename = hduList[0].header['FILENAME'].replace('.fits', '')

            outFilename = '{0:s}/{1:s}_hst1pass_stand.csv'.format(outDir, baseFilename)

            if (not os.path.exists(outFilename)):
                tstring = hduList[0].header['DATE-OBS'] + 'T' + hduList[0].header['TIME-OBS']
                t_acs   = Time(tstring, scale='utc', format='fits')

                dt = t_acs.tcb.decimalyear - self.tRef0.tcb.decimalyear

                ## We use the observation time, in combination with the proper motions to move
                ## the coordinates into the time
                self.refCat['xt'] = self.refCat['x'].values + self.refCat['pm_x'].values * dt
                self.refCat['yt'] = self.refCat['y'].values + self.refCat['pm_y'].values * dt

                self.refCat = coords.getNormalCoordinatesInTable(self.refCat, 'xt', 'yt', self.wcsRef, self.pqr0)

                c_refCat = SkyCoord(ra=self.refCat['alpha'].values * u.deg, dec=self.refCat['delta'].values * u.deg,
                                    frame='icrs')

                xiRef, etaRef = coords.getNormalCoordinates(c_refCat, self.pqr0)

                xiRef  = (xiRef / acsconstants.ACS_PLATESCALE).decompose().value
                etaRef = (etaRef / acsconstants.ACS_PLATESCALE).decompose().value

                df_hst1pass = pd.read_csv(hst1passFile)

                alpha = df_hst1pass['alpha'].values
                delta = df_hst1pass['delta'].values

                selection = ~np.isnan(alpha) & ~np.isnan(delta)

                c_image = SkyCoord(ra=alpha[selection] * u.deg, dec=delta[selection] * u.deg, frame='icrs')

                xi_init, eta_init = coords.getNormalCoordinates(c_image, self.pqr0)

                xi  = np.full(len(df_hst1pass), np.nan) * xi_init.unit
                eta = np.full(len(df_hst1pass), np.nan) * eta_init.unit

                xi[selection]  = deepcopy(xi_init)
                eta[selection] = deepcopy(eta_init)

                xi  = (xi / acsconstants.ACS_PLATESCALE).decompose().value
                eta = (eta / acsconstants.ACS_PLATESCALE).decompose().value

                idx_init, sep_init, _ = c_image.match_to_catalog_sky(c_refCat)

                idx = np.full(len(df_hst1pass), -1, dtype=int)
                sep = np.full(len(df_hst1pass), np.inf) * sep_init.unit

                idx[selection] = deepcopy(idx_init)
                sep[selection] = deepcopy(sep_init)

                sep_pix = sep.to(u.mas) / acsconstants.ACS_PLATESCALE

                hasRefCat = sep_pix < self.max_sep

                ## Find doubly-identified sources and remove them. We use numpy unique
                ## to identify refCat sources cross-matched within MAX_SEP to multiple sources
                ## in the ACS image
                doubleIndices, counts = np.unique(idx[hasRefCat], return_counts=True)

                ## We now create mask for ACS sources that are cross-matched to the same
                ## RefCat sources.
                doubleSources = np.where(np.isin(idx, doubleIndices[counts > 1]))

                ## We remove sources cross-matched to the same RefCat sources.
                hasRefCat[doubleSources] = False

                logger.info("MATCH: {0:d} out of {1:d} selected sources".format(hasRefCat[hasRefCat].size, hasRefCat.size))

                ## Replace the old values with default values
                df_hst1pass['hasRefCat']   = False
                df_hst1pass['refCatID']    = -1
                df_hst1pass['refCatIndex'] = -1
                df_hst1pass['xPred']       = np.nan
                df_hst1pass['yPred']       = np.nan
                df_hst1pass['xRef']        = np.nan
                df_hst1pass['yRef']        = np.nan

                ## Append new columns to the hst1pass results
                df_hst1pass['hasRefCat']                  = deepcopy(hasRefCat)
                df_hst1pass.loc[hasRefCat, 'refCatID']    = self.refCat.iloc[idx[hasRefCat]]['id'].values
                df_hst1pass.loc[hasRefCat, 'refCatIndex'] = deepcopy(idx[hasRefCat])
                df_hst1pass.loc[hasRefCat, 'xPred']       = deepcopy(xi[hasRefCat])
                df_hst1pass.loc[hasRefCat, 'yPred']       = deepcopy(eta[hasRefCat])
                df_hst1pass.loc[hasRefCat, 'xRef']        = deepcopy(xiRef[idx[hasRefCat]])
                df_hst1pass.loc[hasRefCat, 'yRef']        = deepcopy(etaRef[idx[hasRefCat]])

                df_hst1pass.drop(columns=['nAppearances', 'refCatMag', 'dx', 'dy', 'retained', 'weights', 'xi', 'eta',
                                          'xiRef', 'etaRef', 'resXi', 'resEta', 'alpha', 'delta', 'sourceID']).to_csv(
                    outFilename, index=False)

                logger.info("CSV table written to", outFilename)

        ## We now count the number of appearances for each reference star.
        hst1passFilesCSV = sorted(glob.glob("{0:s}/*_stand.csv".format(outDir)))

        logger.info("Found {0:d} crossmatched HST1PASS results files!".format(len(hst1passFilesCSV)))

        ## Initialize table
        nAppearances = np.zeros(len(self.refCat), dtype=int)

        for i, hst1passFilename in enumerate(hst1passFilesCSV):
            logger.info(i, hst1passFilename)

            df_hst1pass = pd.read_csv(hst1passFilename)

            nSources = len(df_hst1pass)

            logger.info("Read {0:d} detected sources".format(nSources))

            selection = df_hst1pass['refCatIndex'] >= 0

            refCatIndices = df_hst1pass[selection]['refCatIndex'].values

            nRefStars = len(refCatIndices)

            logger.info("Found {0:d} detected sources with reference star counterpart".format(nRefStars))

            nAppearances[refCatIndices] += 1

            gc.set_threshold(2, 1, 1)
            ## logger.info('Thresholds:', gc.get_threshold())
            ## logger.info('Counts:', gc.get_count())

            del df_hst1pass
            gc.collect()
            ## logger.info('Counts:', gc.get_count())

        logger.info("ALL DONE!")

        ## Now, for each hst1pass file, we provide an addendum column giving the fractional appearances
        ## of each reference star and its instrumental magnitude (according to the reference catalogue)
        ## We now count the number of appearances for each reference star.
        addendumFilenames = []
        for i, hst1passFilename in enumerate(hst1passFilesCSV):
            logger.info(i, hst1passFilename)

            baseName = os.path.basename(hst1passFilename).replace('.csv', '')

            addendumFilename = '{0:s}/{1:s}_addendum.csv'.format(outDir, baseName)

            if (not os.path.exists(addendumFilename)):
                df_hst1pass = pd.read_csv(hst1passFilename)

                nSources = len(df_hst1pass)

                logger.info("Read {0:d} detected sources".format(nSources))

                selection     = df_hst1pass['refCatIndex'] >= 0
                refCatIndices = df_hst1pass[selection]['refCatIndex'].values
                nRefStars     = refCatIndices.size

                logger.info("Found {0:d} detected sources with reference star counterpart".format(nRefStars))

                df_hst1pass['nAppearances'] = np.nan
                df_hst1pass['refCatMag']    = np.nan

                df_hst1pass.loc[selection, 'nAppearances'] = nAppearances[refCatIndices]
                df_hst1pass.loc[selection, 'refCatMag']    = self.refCat.iloc[refCatIndices]['m'].values

                df_hst1pass[['nAppearances', 'refCatMag']].to_csv(addendumFilename, index=False)

                logger.info("Addendum written to {0:s}".format(addendumFilename))

            addendumFilenames.append(addendumFilename)

        logger.info("ALL DONE!")
        return hst1passFilesCSV, addendumFilenames
'''