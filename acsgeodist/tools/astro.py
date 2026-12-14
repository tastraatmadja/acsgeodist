from copy import deepcopy

from astropy import units as u
from astropy.coordinates import CartesianRepresentation, EarthLocation, get_body_barycentric, SkyCoord
from astropy.io import fits
from astropy.time import Time, TimeDelta
from calcos import orbit
import healpy as hp
import numpy as np
from numpy.linalg import LinAlgError
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import LinearRegression

from acsgeodist.tools import coords, sip, stat

## Astronomical unit (m) IAU 2012
DAU = 149597870.7e3 * u.m

## Speed of light (m/s)
CMPS = 299792458.0 * u.m / u.s

## Light time for 1 au (s)
AULT = DAU / CMPS

## Seconds per day
DAYSEC = 86400.0 * u.s

## Julian year
DJY  = 365.25 * u.yr

## Light time for 1 au, Julian years
AULTY = AULT/DAYSEC/DJY

HP_RESOLUTION = 28
HP_NSIDES     = 2 ** HP_RESOLUTION
HP_NESTED     = True

NAXIS = 2

N_PARAMS = np.array([2, 4, 5])
MAX_N_PARAMS = N_PARAMS[-1]
PARAM_NAMES  = np.array(['ra', 'dec', 'pmra', 'pmdec', 'parallax'])

PARAM_ORDERS_CAPS = np.arange(MAX_N_PARAMS, dtype=int)
PARAM_ORDERS_GAIA = np.array([0, 1, 4, 2, 3], dtype=int)
GAIA_TO_CAPS_PARAM_ORDERS = np.array([0, 1, 3, 4, 2], dtype=int)

MAS_TO_AS = 1.0e-3

AVG_STD_DEV = 0.02 ## Average std deviation of a group of epoch measurements, in arcsec
AVG_VAR = AVG_STD_DEV ** 2

MAX_EXCESS_NOISE_SIG = 1.0

MIN_RMS = 1.e-6
MIN_PARALLAX = -0.5
MAX_PARALLAX = 100.0
MAX_PROPERMOTIONS = 500.0

EXCESS_NOISE_TOO_LARGE  = (-220)
RMS_TOO_LARGE           = (-200)
RMS_ABNORMALLY_SMALL    = (-250)
NOT_ENOUGH_OBSERVATIONS = (-300)
VERY_NEGATIVE_PARALLAX  = (-111)
PARALLAX_TOO_HIGH       = (-110)
HIGH_PROPER_MOTION      = (-222)
PROGRAM_STAR            = (-999)

REG = LinearRegression(fit_intercept=False, copy_X=False)

'''
Given a SkyCoord object c, return the source ID of an ACS source using healpix, assuming that the healpix resolution is
28, giving n_sides = 2 ** 28. We also use nested scheme for generating the ID. The resolution is small enough so that 
even sources close to each other can have unique id.
'''
def generateSourceID(c, prefix='ACS'):
    pixId = hp.pixelfunc.ang2pix(HP_NSIDES, c.dec.to_value(u.radian), c.ra.to_value(u.radian),
                                 nest=HP_NESTED, lonlat=True)
    format = '{0:s}{1:018d}'
    if hasattr(pixId, '__iter__'):
        return [format.format(prefix, this_pix_id) for this_pix_id in pixId]
    else:
        return format.format(prefix, pixId)

def getSourceID(alpha, delta, prefic='ACS'):
    pixId = hp.pixelfunc.ang2pix(HP_NSIDES, delta.to_value(u.radian), alpha.to_value(u.radian),
                                 nest=HP_NESTED, lonlat=True)

    return 'ACS{0:018d}'.format(pixId)

'''
Given a list of HST SPT and FLC files, return the position and velocity of the telescope at the middle of the exposure.
Position and Velocity is return as a CartesianRepresentation object. Also return the mid-exposure time in the form of 
a Time object.
'''
def getHSTPosVelTime(sptFiles, dataFiles):
    x = []
    y = []
    z = []

    v_x = []
    v_y = []
    v_z = []

    times = []
    for sptFile, dataFile in zip(sptFiles, dataFiles):
        orb = orbit.HSTOrbit(sptFile)
        hdu = fits.open(dataFile)

        expStart = Time(hdu[0].header['EXPSTART'], format='mjd')
        expTime  = hdu[0].header['EXPTIME']
        timeMid  = expStart + TimeDelta(0.5 * expTime, format='sec')

        times.append(timeMid.mjd)

        (rect_hst, vel_hst) = orb.getPos(timeMid.mjd)

        x.append(rect_hst[0])
        y.append(rect_hst[1])
        z.append(rect_hst[2])

        v_x.append(vel_hst[0])
        v_y.append(vel_hst[1])
        v_z.append(vel_hst[2])

    x = np.array(x)
    y = np.array(y)
    z = np.array(z)

    v_x = np.array(v_x)
    v_y = np.array(v_y)
    v_z = np.array(v_z)

    times = np.array(times)

    pv = (CartesianRepresentation(x, y, z, unit=u.km), CartesianRepresentation(v_x, v_y, v_z, unit=u.km / u.s))
    t  = Time(times, scale='ut1', format='mjd')
    return pv, t

def solve_kepler(M, e, tol=1e-12, max_iter=100):
    M = np.mod(M, 2.0 * np.pi)
    if (e <= 0.0):
        return M
    else:
        E = M + e*np.sin(M) if np.ndim(e) == 0 else M + np.asarray(e) * np.sin(M)
        for _ in range(max_iter):
            dE = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
            E -= dE
            if np.max(np.abs(dE)) < tol:
                break
        return E

def getOrbitPlaneCoordinates(t, tp, P, e):
        dt = (t.tcb.decimalyear - tp.tcb.decimalyear)
        M = np.mod(2.0 * np.pi * dt / P, 2.0 * np.pi)
        E = solve_kepler(M, e)
        return np.cos(E) - e, np.sqrt(1.0 - e * e) * np.sin(E), M, e

def getAstrometricModel(t, t_ref, model=3, pqr0=None, site=None, pv=None, e=0.0,
                        tp=Time(2017.5, format='decimalyear', scale='tcb'), P=10.0 * u.yr):
    if pqr0 is None:
        pqr0 = np.zeros((3,3))
    if site is None:
        site = EarthLocation.from_geocentric(0.0 * u.m, 0.0 * u.m, 0.0 * u.m)
    elif isinstance(site, str):
        site = EarthLocation.of_site(site)

    ## Earth barycentric position at time t
    ebp = get_body_barycentric('earth', t)

    ## Position and velocity of the observer at site
    if pv is None:
        pv = site.get_gcrs_posvel(t)

    ## Barycentric position of the observer
    eb = ebp.xyz.T.to(u.au) + pv[0].xyz.T.to(u.au)

    ## Proper motion time including Roemer's effect
    dt = (t.tdb.decimalyear - t_ref.tdb.decimalyear + (eb.to_value(u.au) @ pqr0[2].reshape((3, -1))).flatten() * AULTY.value) * u.yr

    ## Orbital motion
    if (model > 3):
        n_params = 9
        X, Y, _, _ = getOrbitPlaneCoordinates(t, tp, P.to_value(u.yr), e)
    else:
        n_params = N_PARAMS[model - 1]

    H = np.zeros((2 * t.size, n_params))

    for axis in range(NAXIS):
        H[axis::2, axis] = 1.0

        if (model > 1):
            H[axis::2, NAXIS + axis] = dt

            if (model > 2):
                H[axis::2, 4] = -(eb.to_value(u.au) @ pqr0[axis].reshape((3,-1))).flatten()

                if (model > 3):
                    H[axis::2, 5 + axis] = X
                    H[axis::2, 7 + axis] = Y
    return H

def getAstrometricModels(t, t_ref, maxNModel=3, models=None, pqr0=None, site=None, pv=None, e=0.0,
                         tp=Time(2016.0, format='decimalyear', scale='tcb'), P=10.0 * u.yr):
    if (maxNModel > 0):
        models = np.arange(maxNModel, dtype=int)
    elif (models is None):
        models = [2, 3]
    return [getAstrometricModel(t, t_ref, model=model_index+1, pqr0=pqr0, site=site, pv=pv, e=e, tp=tp, P=P)
            for model_index in models]

'''
def solveAstrometry(X, y, w, nIter=20):
    astro_solution = np.zeros(X.shape[1])
    res            = np.zeros(X.shape[0])
    for iter in range(nIter):
        REG.fit(X, y, sample_weight=w)

        astro_solution = REG.coef_[0]

        res = y - REG.predict(X)

        try:
            mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(res.reshape((-1, 2)), w[::2])

            z = stat.getMahalanobisDistances(res.reshape((-1, 2)), mean, np.linalg.inv(cov))

            ## We now use the z statistics to re-calculate the weights
            w = np.repeat(stat.wdecay(z), 2)
        except np.linalg.LinAlgError:
            print("LINEAR ALGEBRA ERROR: SINGULAR MATRIX")
            break

    return astro_solution, w, res
''';

def concatenate(catalog1, catalog2):
    ra     = np.hstack([catalog1.ra.deg, catalog2.ra.deg]) * u.deg
    dec    = np.hstack([catalog1.dec.deg, catalog2.dec.deg]) * u.deg
    pm_ra  = np.hstack([catalog1.pm_ra_cosdec.value, catalog2.pm_ra_cosdec.value]) * u.mas / u.yr
    pm_dec = np.hstack([catalog1.pm_dec.value, catalog2.pm_dec.value]) * u.mas / u.yr
    time   = np.hstack([catalog1.obstime.tcb.decimalyear, catalog2.obstime.tcb.decimalyear])

    return SkyCoord(ra=ra, dec=dec, pm_ra_cosdec=pm_ra, pm_dec=pm_dec,
                    obstime=Time(time, format='decimalyear', scale='tcb'),
                    distance=1.0e+9 * u.pc, frame='icrs')

def solveAstrometry(df, pqr0, t0=Time(2017.5, format='decimalyear', scale='tcb'),
                    max_n_model=3, models=None, max_iter=100, n_sigma_threshold=3, use_table_weights=True,
                    update_weights=True, verbose=False, site=None, accept_max_model=False, min_dt = 1.0,
                    outlier_threshold=0.2, eccentricity=0.0, period=10.0 * u.yr,
                    t_periastron=Time(2016.0, format='decimalyear', scale='tcb')):
    ## Just to be safe, get rid of any measurements with NaN xi and eta
    ## df = df.loc[~df[['xi', 'eta']].isna().any(axis=1)].reset_index(drop=True)

    if t0 is None:
        t0 = Time(df['time_tcb'].median(), format='decimalyear', scale='tcb')

    xi, eta, t, vafactor = df[['xi', 'eta', 'time_tcb', 'vafactor']].values.astype(float).T

    dt = t.max() - t.min()

    t = Time(t.astype(float), format='decimalyear', scale='tcb')

    n_data = NAXIS * xi.size

    y = np.zeros((n_data, 1))

    y[0::2, 0] = xi * vafactor
    y[1::2, 0] = eta * vafactor

    w = np.ones(len(df))

    best_solution = np.zeros(N_PARAMS[-1])
    best_cov = np.zeros((N_PARAMS[-1], N_PARAMS[-1]))
    best_rms = 0
    best_red_chi_sq = np.nan
    best_dof = np.nan
    best_model = -1
    best_F = np.nan
    best_p_val = 1.0

    flux_mean = df['z'].median()
    std_flux  = stat.getRobustStdDev(df['z'].values)
    median_q  = df['q'].median()

    indices = np.arange(xi.size)

    prev_n_pars = 0
    prev_chi_sq = np.inf
    prev_dof = 0

    sigma_prob = stats.norm.cdf(n_sigma_threshold) - stats.norm.cdf(-n_sigma_threshold)

    alpha_threshold = 1.0 - sigma_prob

    if verbose:
        print("ALPHA = {0:0.3e}".format(alpha_threshold))

    if (max_n_model > 0):
        models = np.arange(max_n_model, dtype=int)
    elif (models is None):
        models = [2, 3]

    if (n_data > N_PARAMS[0]) and (dt > min_dt):
        ## Run model selection if there are at least 2 epochs
        prev_chi_sq = np.inf
        for i_model, model in enumerate(models):
            ## The models does not change so we initialize them outside the loop
            X = getAstrometricModel(t, t0, model=model+1, pqr0=pqr0, site=site,
                                    e=eccentricity, tp=t_periastron, P=period)
            if ((model+1) > 3):
                n_params = 9
            else:
                n_params = N_PARAMS[model]

            if (n_data > n_params):
                w = np.ones(NAXIS * len(df))
                if use_table_weights:
                    n_non_zero_weights = len(df.loc[df['weights'] >= outlier_threshold])
                    weight_sum = df['weights'].sum()
                    if ((n_non_zero_weights > n_params) and (weight_sum > n_params)):
                        w = np.repeat(df['weights'].values, NAXIS)

                indices = np.arange(xi.size)

                rms = np.inf
                chi_sq = np.inf
                red_chi_sq = np.inf
                dof = y.size - n_params
                for iteration in range(max_iter):
                    W = sparse.block_diag(w)

                    XTW = X.T @ W

                    A = XTW @ X
                    b = XTW @ y

                    theta = np.linalg.solve(A, b)

                    r = (y - X @ theta).flatten()

                    rss = (w * r ** 2).sum()

                    n_outlier = w[w <= outlier_threshold].size

                    dof = float(y.size - n_outlier - theta.size)

                    chi_sq = (r.T @ W @ r)

                    cov_theta = rss * np.linalg.pinv(A) / dof

                    red_chi_sq = 0.0
                    if (dof > 0):
                        red_chi_sq = chi_sq / dof

                    rms = np.sqrt((r ** 2).mean())

                    ## print(iteration, beta, rms, rms_xi, rms_eta)

                    ## We now recalculate the weights of individual observations by
                    ## calculating the residuals between the model and the observations,
                    ## then calculate the Mahalanobis distance
                    w_sum_prev = w.sum()

                    mean_r, cov_r = stat.estimateMeanAndCovarianceMatrixRobust(r.reshape((-1, 2)), w[::2])

                    try:
                        z = stat.getMahalanobisDistances(r.reshape((-1, 2)), mean_r, np.linalg.pinv(cov_r))

                        ## We now use the z statistics to re-calculate the weights
                        w = np.repeat(stat.wdecay(z), NAXIS)
                    except np.linalg.LinAlgError:
                        print("LINEAR ALGEBRA ERROR: SINGULAR MATRIX")
                        break

                    ## What we now 'retained' are those stars with full weight
                    retained = w >= 1.0

                    rejected = w <= 0

                    w_sum_new = w.sum()

                    w_sum_diff = np.abs(w_sum_new - w_sum_prev) / w_sum_new

                    if verbose:
                        print((iteration + 1),
                              "N_OBS = {0:d}/{1:d}".format(xi[retained[::NAXIS]].size, (xi.size)),
                              "N_OUTLIER = {:d}".format(n_outlier),
                              "RMS = {0:.2f} mas".format(rms * 1000.0),
                              "RED_CHI_SQ = {0:.3f}".format(red_chi_sq), "DOF: {:0.0f}".format(dof),
                              "W_SUM = {0:0.2f}".format(w_sum_new), theta.flatten())
                    ## Break if the weights does not change by much
                    if ((w_sum_diff <= 1.e-6) or (retained[retained].size <= N_PARAMS[model])):
                        if (retained[retained].size <= N_PARAMS[model]):
                            print("Failure to find a solution, breaking off iteration")
                        break
                    else:
                        X = X[~rejected]
                        y = y[~rejected]
                        w = w[~rejected]
                        r = r[~rejected]

                        indices = indices[~rejected[::NAXIS]]

                ## Do F-test do determine the best model
                p2_min_p1 = X.shape[1] - prev_n_pars

                F = (prev_chi_sq - chi_sq) * dof / chi_sq / p2_min_p1

                P_val = stats.f.sf(F, p2_min_p1, dof)

                ## Take this model if it is better than the previous one
                if (P_val < alpha_threshold) or accept_max_model:
                    best_solution = deepcopy(theta)
                    best_cov = deepcopy(cov_theta)
                    best_rms = rms
                    best_red_chi_sq = red_chi_sq
                    best_model = model + 1
                    best_p_val = P_val
                    best_dof = dof
                    best_F = F

                    if update_weights:
                        df.loc[indices, 'weights'] = w[0::NAXIS]
                        df.loc[indices, 'resXi']  = r[0::NAXIS] * 1000.0
                        df.loc[indices, 'resEta'] = r[1::NAXIS] * 1000.0

                if verbose:
                    print("MODEL {:d}".format(model+1), "RMS = {0:0.3f} mas".format(rms * 1000.0),
                          "F: {0:0.3f} P_VAL = {1:0.3e}".format(F, P_val), theta.flatten())

                prev_chi_sq = chi_sq
                prev_n_pars = X.shape[1]
                prev_dof = dof
    else:
        ## Initialize the weights as unity
        w = np.ones(len(df))

        indices = np.arange(xi.size)

        best_solution = np.zeros(NAXIS)
        best_cov = np.zeros((NAXIS, NAXIS))

        x = np.vstack([xi, eta]).T
        cov = np.diag([AVG_VAR, AVG_VAR])
        if (w.sum() > 1):
            w_sum_prev = w.sum()

            mean = np.zeros(NAXIS)
            this_cov = np.zeros((NAXIS, NAXIS))
            for iteration in range(max_iter):
                mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(x, w)
                this_cov = cov / float(np.sum(w) - 1)

                try:
                    z = stat.getMahalanobisDistances(x, mean, np.linalg.pinv(cov))
                    w = stat.wdecay(z)
                except LinAlgError:
                    w = np.zeros(w.size)
                    print("LINEAR ALGEBRA ERROR: SINGULAR MATRIX")
                    break

                rejected = w <= 0.0

                w_sum = w.sum()

                w_sum_diff = np.abs(w_sum - w_sum_prev) / w_sum

                w_sum_prev = w_sum

                if ((w_sum_diff <= 1.e-6) or (w_sum <= 1.0)):
                    break
                else:
                    x = x[~rejected]
                    w = w[~rejected]

                    indices = indices[~rejected]

            if update_weights:
                df.loc[indices, 'weights'] = w

        elif ((w.sum() > 0) and (w.size > 1)):
            mean, _ = stat.estimateMeanAndCovarianceMatrixRobust(x, w)
            cov = np.cov(x.T) / float(w.size - 1)
        elif (xi.size > 1):
            mean, this_cov = stat.estimateMeanAndCovarianceMatrix(x)
        else:
            mean = np.zeros(NAXIS)
            mean[0] = xi[0]
            mean[1] = eta[0]

        best_solution[0] = mean[0]
        best_solution[1] = mean[1]

        best_cov = deepcopy(cov)

        best_rms = 0.0
        best_red_chi_sq = 0.0
        best_model = -1
        best_p_val = 1.0

    npars_out = np.min([N_PARAMS[-1], best_solution.size])

    ## parse output to a dataframe
    solution_output = np.zeros(N_PARAMS[-1])
    solution_output[:npars_out] = best_solution[:npars_out].flatten()

    cov_output = np.zeros((N_PARAMS[-1], N_PARAMS[-1]))
    if (best_model > 3):
        for i in range(N_PARAMS[-1]):
            for j in range(i, N_PARAMS[-1]):
                cov_output[i,j] = best_cov[i,j]
                cov_output[j,i] = cov_output[i,j]
    else:
        triu_indices = np.triu_indices(best_solution.size)

        cov_output[triu_indices] = best_cov[triu_indices]

    triu_indices_all = np.triu_indices(N_PARAMS[-1])
    cov_output = cov_output[triu_indices_all].flatten()

    c = coords.getCelestialCoordinatesFromNormalCoordinates(solution_output[0] * u.arcsec,
                                                            solution_output[1] * u.arcsec,
                                                            coords.getCelestialCoordinatesOfNormalTriad(pqr0))
    source_name = generateSourceID(c)

    df['sourceID'] = source_name

    dict = {'source_name': source_name,
            PARAM_NAMES[0]: c.ra.deg,
            PARAM_NAMES[1]: c.dec.deg,
            PARAM_NAMES[2]: (solution_output[2] * u.arcsec / u.yr).to_value(u.mas / u.yr),
            PARAM_NAMES[3]: (solution_output[3] * u.arcsec / u.yr).to_value(u.mas / u.yr),
            PARAM_NAMES[4]: (solution_output[4] * u.arcsec).to_value(u.mas)}

    pm_total = np.sqrt(dict[PARAM_NAMES[2]] ** 2 + dict[PARAM_NAMES[3]] ** 2)

    for i in range(MAX_N_PARAMS):
        col_name = '{:s}_error'.format(PARAM_NAMES[i])
        k = sip.getLowerTriangularIndex(i, i, MAX_N_PARAMS)
        dict[col_name] = np.sqrt(cov_output[k]) * 1000.0 ## Conversion to miliarcsecond

    for i in range(MAX_N_PARAMS - 1):
        for j in range(i + 1, MAX_N_PARAMS):
            col_name = '{0:s}_{1:s}_corr'.format(PARAM_NAMES[i], PARAM_NAMES[j])
            k = sip.getLowerTriangularIndex(i, j, MAX_N_PARAMS)
            ki = sip.getLowerTriangularIndex(i, i, MAX_N_PARAMS)
            kj = sip.getLowerTriangularIndex(j, j, MAX_N_PARAMS)
            if ((cov_output[ki] > 0) and (cov_output[kj] > 0)):
                dict[col_name] = cov_output[k] / np.sqrt(cov_output[ki] * cov_output[kj])
            else:
                dict[col_name] = 0.0

    flux = 10.00 ** (-0.4 * df['W'].values)
    std_flux = stat.getRobustStdDev(flux)
    if (df.loc[indices, 'weights'].sum() > 0):
        flux_mean = stat.getWeightedAverage(flux[indices], df.loc[indices, 'weights'])
        median_q = df.loc[indices, 'q'].median()
    else:
        flux_mean = np.nanmedian(flux)
        median_q = df['q'].median()

    dict['ref_epoch'] = t0.tcb.decimalyear
    dict['rms'] = best_rms * 1000.0 ## Conversion to miliarcsecond
    dict['red_chi_sq'] = best_red_chi_sq
    dict['n_obs'] = xi.size
    dict['n_used'] = len(df.loc[df['weights'] >= outlier_threshold])
    dict['dt'] = df['time_tcb'].max() - df['time_tcb'].min()
    dict['best_model'] = best_model
    dict['F_stat'] = best_F
    dict['p_val'] = best_p_val
    dict['problem'] = 0
    dict['usable'] = True

    if (n_data <= N_PARAMS[0]):
        dict['problem'] = NOT_ENOUGH_OBSERVATIONS
    if (dict['rms'] < MIN_RMS):
        dict['problem'] = RMS_ABNORMALLY_SMALL
    if (pm_total > MAX_PROPERMOTIONS):
        dict['problem'] = HIGH_PROPER_MOTION
    if (dict[PARAM_NAMES[4]] < MIN_PARALLAX):
        dict['problem'] = VERY_NEGATIVE_PARALLAX
    if (dict[PARAM_NAMES[4]] > MAX_PARALLAX):
        dict['problem'] = PARALLAX_TOO_HIGH

    if (dict['problem'] < 0):
        dict['usable'] = False

    dict['q_median'] = median_q
    dict['mag_mean'] = -2.5 * np.log10(flux_mean)
    dict['flux_mean'] = flux_mean
    dict['std_flux'] = std_flux

    if (best_model == 4):
        A = best_solution[5] * 1000.0
        B = best_solution[6] * 1000.0
        F = best_solution[7] * 1000.0
        G = best_solution[8] * 1000.0

        k = 0.5 * (A * A + B * B + F * F + G * G)
        m = A * G - B * F
        j = np.sqrt(k * k - m * m)
        v = np.sqrt(j + k)

        dict['orbit_eccentricity'] = eccentricity
        dict['t_periastron'] = t_periastron.tcb.decimalyear
        dict['orbit_period'] = period.to_value(u.yr)
        dict['A'] = A
        dict['B'] = B
        dict['F'] = F
        dict['G'] = G
        dict['u'] = v

    df_solution = pd.DataFrame(dict, index=[0])
    df_solution['p_val'] = df_solution['p_val'].map('{:.6e}'.format)

    return df_solution, df[['sourceID', 'weights', 'resXi', 'resEta']]

def getCDMatrix(xiInt, etaInt, xiRef, etaRef, weights=None, max_iter=100, verbose=False):
    ## Select only stars with finite values. No NaNs.
    selection0 = np.isfinite(xiInt) & np.isfinite(etaInt) & np.isfinite(xiRef) & np.isfinite(etaRef)

    n_data = xiInt[selection0].size

    selection = selection0
    ## Additional selection if weights is not None
    weights2 = None
    if weights is not None:
        selection = selection0 & np.isfinite(weights) & (weights > 0)
        weights2  = weights[selection]

    H, _ = sip.buildModel(xiInt, etaInt, 1, scalerX=1.0, scalerY=1.0)

    n_pars = H.shape[1]

    reg = LinearRegression(fit_intercept=False, copy_X=True)

    C1 = np.zeros(n_pars)
    C2 = np.zeros_like(C1)
    if (selection[selection].size > n_pars):
        reg.fit(H[selection], xiRef[selection], sample_weight=weights2)

        C1 = reg.coef_

        reg.fit(H[selection], etaRef[selection], sample_weight=weights2)

        C2 = reg.coef_
    elif ((selection0[selection0].size > n_pars) and (weights is not None) and (weights[selection].sum() < n_pars)):
        selection = selection0

        weights2 = np.zeros(xiInt.size)

        ## Initialize the weights with unity
        weights2[selection] = 1.0
        for iteration in range(max_iter):
            reg.fit(H[selection], xiRef[selection], sample_weight=weights2[selection])

            C1 = reg.coef_

            reg.fit(H[selection], etaRef[selection], sample_weight=weights2[selection])

            C2 = reg.coef_

            rx = xiRef[selection] - H[selection] @ C1
            ry = etaRef[selection] - H[selection] @ C2

            residuals = np.vstack([rx, ry]).T

            mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(residuals, weights2[selection])

            previousWeightSum = weights2.sum()

            weights2[selection] = stat.wdecay(stat.getMahalanobisDistances(residuals, mean, np.linalg.pinv(cov)))

            weightSum = weights2.sum()

            weightSumDiff = np.abs(weightSum - previousWeightSum) / weightSum

            if verbose:
                print((iteration+1), C1, C2,
                      np.sqrt(np.nanmean(weights2[selection] * (rx.flatten() ** 2)) / weights2[selection].sum()) * 3600.0 * 1000,
                      np.sqrt(np.nanmean(weights2[selection] * (ry.flatten() ** 2)) / weights2[selection].sum()) * 3600.0 * 1000,
                      weightSum, weightSumDiff
                      )

            if (weightSumDiff <= 1.0e-12):
                break

            selection[weights2 <= 0.0] = False

    return np.vstack([C1, C2])