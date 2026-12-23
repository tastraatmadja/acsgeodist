from acsgeodist import acsconstants
from acsgeodist.tools import astro, bspline, coords, litho, plotting, sip, stat
from acsgeodist.tools.time import convertTime
from astropy import table
from astropy import units as u
from astropy.coordinates import Angle, SkyCoord
from astropy.io import ascii, fits
from astropy.table import QTable
from astropy.time import Time
from astropy.visualization import ZScaleInterval
from astropy.wcs import WCS
from astroquery.gaia import Gaia
from copy import deepcopy
import gc
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import pyplot as plt, ticker
import multiprocessing as mp
import numpy as np
import os
import pandas as pd
from photutils.aperture import CircularAperture
from scipy import interpolate, linalg, sparse
import seaborn as sns
from sklearn import linear_model, model_selection
import time

NAXIS = acsconstants.NAXIS

N_PARS_TDD = 2

## Cross-matching parameters
Q_MIN   = 1.e-6
Q_MAX   = 1.0
MAX_SEP = 3.0 * u.pix
HEIGHT  = 0.5 * u.deg
WIDTH   = HEIGHT

N_ITER_OUTER   = 10
N_ITER_INNER   = 100
N_ITER_CD      = 5

W_OUT = 0.2

retainedColor  = 'k'
nonFullColor   = '#fc8d59' ## Orange
discardedColor = 'r'

cMap = 'Greys'

markerSize = 3

dX, dMX = 1000, 200
dY, dMY = 500, 100

xLabel, yLabel = r'$X$ [pix]', r'$Y$ [pix]'

class SIPEstimator:
    def __init__(self, referenceCatalog, referenceWCS, tRef0, qMax=0.5, min_n_app=3, max_pix_tol=1.0,
                 min_n_refstar=100, min_refstar_ratio = 0.0, individualZP=True, rotate='orientat',
                 make_lithographic_and_filter_mask_corrections=True, own_d2imtable=True, cross_match=True,
                 min_ruwe=0.8, max_ruwe=1.2, use_central_star=False, sigma_clipping=False, n_sigma=3,
                 swap_chip_number=False):
        self.individualZP      = individualZP
        self.refCat            = deepcopy(referenceCatalog)
        self.wcsRef            = deepcopy(referenceWCS)
        self.tRef0             = deepcopy(tRef0)
        self.qMax              = qMax
        self.min_n_app         = min_n_app
        self.max_pix_tol       = max_pix_tol
        self.min_n_refstar     = min_n_refstar
        self.min_refstar_ratio = min_refstar_ratio
        self.ra0               = float(self.wcsRef.to_header()['CRVAL1']) * u.deg
        self.dec0              = float(self.wcsRef.to_header()['CRVAL2']) * u.deg
        self.c0                = SkyCoord(ra=self.ra0, dec=self.dec0, frame='icrs')
        self.pqr0              = coords.getNormalTriad(self.c0)
        self.rotate            = rotate
        self.use_central_star  = use_central_star
        self.sigma_clipping = sigma_clipping
        self.n_sigma = n_sigma
        self.swap_chip_number = swap_chip_number ## USE IN OLD HST1PASS RESULT WHERE K = 2 IS FOR CHIP 1 (TOP CHIP)
        if (self.rotate is not None):
            self.rotate = self.rotate.lower()

        self.make_lithographic_and_filter_mask_corrections = make_lithographic_and_filter_mask_corrections
        self.own_d2imtable = own_d2imtable

        if self.make_lithographic_and_filter_mask_corrections and self.own_d2imtable:
            correctionTableDir = os.environ['ACSGEODIST_CONFIG']

            dtab_chip1_path = '{0:s}/wfc1.f606w.64x64.dtab'.format(correctionTableDir)
            dtab_chip2_path = '{0:s}/wfc2.f606w.64x64.dtab'.format(correctionTableDir)
            ftab_chip1_path = '{0:s}/wfc1.f606w.64x64.ffftab'.format(correctionTableDir)
            ftab_chip2_path = '{0:s}/wfc2.f606w.64x64.ffftab'.format(correctionTableDir)

            self.dtabs = [dtab_chip2_path, dtab_chip1_path]
            self.ftabs = [ftab_chip2_path, ftab_chip1_path]
        else:
            self.dtabs = None
            self.ftabs = None

        self.cross_match = cross_match

        if self.cross_match:
            Gaia.MAIN_GAIA_TABLE = "gaiadr4.gaia_source"
            Gaia.ROW_LIMIT       = -1

            self.min_ruwe = min_ruwe
            self.max_ruwe = max_ruwe

            g = Gaia.query_object_async(coordinate=self.c0, width=WIDTH, height=HEIGHT)

            gaia_selection = (g['ruwe'] >= self.min_ruwe) & (g['ruwe'] <= self.max_ruwe)

            g = g[gaia_selection]

            self.gdrx_id = np.array(['GDR4_{0:d}'.format(sourceID) for sourceID in g['source_id']], dtype=str)

            self.c_gdrx = SkyCoord(ra=g['ra'].value * u.deg, dec=g['dec'].value * u.deg,
                              pm_ra_cosdec=g['pmra'].value * u.mas / u.yr, pm_dec=g['pmdec'].value * u.mas / u.yr,
                              obstime=Time(g['ref_epoch'].value, format='jyear', scale='tcb'))

        if (not self.individualZP):
            print("INDIVIDUAL CHIP ZERO POINT = FALSE. ZERO POINT FOR CHIP 2 IS MEASURED RELATIVE TO CHIP 1.")

        plotting.def_plot_values_large(usetex=False)

    def processHST1PassFile(self, pOrder, hst1passFile, imageFilename, addendumFilename=None, detectorName='WFC',
                            outDir='.', individualZP=None, own_d2imtable=None, rotate='orientat', **kwargs):
        if (addendumFilename is None):
            addendumFilename = hst1passFile.replace('.csv', '_addendum.csv')
        if (individualZP is not None):
            self.individualZP = individualZP
        if (rotate is not None):
            self.rotate = rotate.lower()
        if (own_d2imtable is not None):
            self.own_d2imtable = own_d2imtable

        if (not self.individualZP):
            print("INDIVIDUAL CHIP ZERO POINT = FALSE. ZERO POINT FOR CHIP 2 IS MEASURED RELATIVE TO CHIP 1.")
        if (self.rotate is not None):
            print("INITIAL SKY FRAME ROTATION IS USING {}".format(self.rotate))
        else:
            print("NO INITIAL SKY FRAME ROTATION IS PERFORMED!")
        if self.use_central_star:
            print("MOST-CENTRAL STAR IS USED AS INITIAL SHIFT")
        if self.sigma_clipping:
            print("USING SIGMA CLIPPING TO IDENTIFY OUTLIERS")
        if self.swap_chip_number:
            print("K NUMBER SWAPPED IN HST1PASS RESULTS")

        self.detectorName = detectorName
        self._setDetectorParameters()
        '''
        print(self.n_chips, self.chip_numbers, self.header_numbers, self.chip_labels,
              self.X0, self.Y0, self.XRef, self.YRef, self.scalerX, self.scalerY)
        ''';

        hduList = fits.open(imageFilename)

        rootname   = hduList[0].header['ROOTNAME']
        filterName = hduList[0].header['FILTER1']
        if ('clear' in filterName.lower()):
            filterName = hduList[0].header['FILTER2']

        tExp = float(hduList[0].header['EXPTIME'])
        tstring = hduList[0].header['DATE-OBS'] + 'T' + hduList[0].header['TIME-OBS']
        t_acs = Time(tstring, scale='ut1', format='fits')

        pa_v3 = Angle(float(hduList[0].header['PA_V3']) * u.deg).wrap_at('360d').value

        posTarg1 = float(hduList[0].header['POSTARG1'])
        posTarg2 = float(hduList[0].header['POSTARG2'])

        ## dt = t_acs.tcb.jyear - self.tRef0.tcb.jyear
        dt = t_acs.tcb.decimalyear - self.tRef0.tcb.decimalyear

        ## We use the observation time, in combination with the proper motions to move
        ## the coordinates into the time
        self.refCat['xt'] = self.refCat['x'].values + self.refCat['pm_x'].values * dt
        self.refCat['yt'] = self.refCat['y'].values + self.refCat['pm_y'].values * dt

        hst1pass = table.hstack([ascii.read(hst1passFile, format='csv'), ascii.read(addendumFilename, format='csv')])

        if self.swap_chip_number:
            chip1_selection = hst1pass['k'] == 1

            hst1pass['k'][chip1_selection] = 2
            hst1pass['k'][~chip1_selection] = 1

        okayToProceed, nGoodData, refStarRatios = self._getOkayToProceed(hst1pass)

        print("OKAY TO PROCEED:", okayToProceed)

        self.data = None

        if okayToProceed:
            ## Final table filename
            outTableFilename = '{0:s}/{1:s}_hst1pass_stand_pOrder{2:d}_resids.csv'.format(outDir, rootname, pOrder)

            if (not os.path.exists(outTableFilename)):
                startTime0 = time.time()

                ## Plotting detected sources
                xSize1 = 10
                ySize1 = xSize1

                nRows = self.n_chips
                nCols = 1

                fig1, axes = plt.subplots(figsize=(xSize1, ySize1), nrows=nRows, ncols=nCols, rasterized=True,
                                          squeeze=False)

                ## Save the old match residuals before it is wiped out
                delX = hst1pass['xPred'] - hst1pass['xRef']
                delY = hst1pass['yPred'] - hst1pass['yRef']

                matchRes = np.sqrt(delX ** 2 + delY ** 2)

                ## Remove the xPred, yPred, xRef, and yRef columns
                hst1pass.remove_columns(['xPred', 'yPred', 'xRef', 'yRef'])

                ## Change the columns with default values
                hst1pass['xCorr']    = np.nan ## SIP-corrected coordinates in the xy detector frame
                hst1pass['yCorr']    = np.nan
                hst1pass['uPred']    = np.nan ## SIP-corrected coordinates transformed into uv focal-plane frame
                hst1pass['vPred']    = np.nan
                hst1pass['uRef']     = np.nan ## Reference sky coordinates (``true'') but transformed into the uv frame
                hst1pass['vRef']     = np.nan
                hst1pass['du']       = np.nan ## Residuals between predicted and true uv-frame coordinates
                hst1pass['dv']       = np.nan
                hst1pass['retained'] = False
                hst1pass['weights']  = 0.0  ## Final weights for all detected sources in the chip
                hst1pass['uncerts']  = 0.0  ## Estimated uncertainties
                hst1pass['xi']       = np.nan ## Predicted sky coordinates in gnomonic projection (i.e. normal projection)
                hst1pass['eta']      = np.nan
                hst1pass['xiRef']    = np.nan ## Reference sky coordinates (``true'') in gnomonic projection
                hst1pass['etaRef']   = np.nan
                hst1pass['resXi']    = np.nan ## Residuals between predicted and true sky coordinates
                hst1pass['resEta']   = np.nan
                hst1pass['ra']       = np.nan ## Predicted sky coordinates in equatorial frame
                hst1pass['dec']      = np.nan
                hst1pass['sourceID'] = np.zeros(len(hst1pass), dtype='<U24')

                if not self.individualZP:
                    dxs, dys, rolls, coeffsAs, coeffsBs = [], [], [], [], []

                corners = []

                self.data = self._getOutputDataFrame(pOrder)

                for jj, (chip, ver, chipTitle) in enumerate(zip(self.chip_numbers,
                                                                self.header_numbers,
                                                                self.chip_labels)):
                    startTime = time.time()

                    jjj = self.n_chips - ver  ## Index for plotting

                    hdu = hduList['SCI', ver]

                    k = 1
                    if (self.detectorName == 'WFC'):
                        k = int(hdu.header['CCDCHIP'])

                    naxis1 = int(hdu.header['NAXIS1'])
                    naxis2 = int(hdu.header['NAXIS2'])

                    ## Zero point of the y coordinates.
                    if (ver == 1):
                        yzp = 0.0
                    else:
                        yzp += float(naxis2)

                    orientat = Angle(float(hdu.header['ORIENTAT']) * u.deg).wrap_at('360d').value
                    vaFactor = float(hdu.header['VAFACTOR'])

                    selection = (hst1pass['k'] == k) & (hst1pass['refCatIndex'] >= 0) & (hst1pass['q'] > 0) & (
                                hst1pass['q'] <= self.qMax) & (~np.isnan(hst1pass['nAppearances'])) & (
                                            hst1pass['nAppearances'] >= self.min_n_app) & (~np.isnan(matchRes)) & (
                                            matchRes <= self.max_pix_tol)

                    refStarIdx = hst1pass[selection]['refCatIndex'].value

                    nData = len(refStarIdx)

                    print("CHIP:", chipTitle, "P_ORDER:", pOrder, "N_STARS:", nData)

                    ## Here the sky coordinates are corrected by aberration (VAFACTOR) because we want
                    ## these sky coordinates as observed by the detector
                    xi  = self.refCat.iloc[refStarIdx]['xt'].values / vaFactor
                    eta = self.refCat.iloc[refStarIdx]['yt'].values / vaFactor

                    XC = hst1pass['X'][selection].value - self.X0
                    YC = hst1pass['Y'][selection].value - self.Y0[jj]

                    if ((self.detectorName == 'WFC') and self.make_lithographic_and_filter_mask_corrections
                            and self.own_d2imtable):
                        dcorr = np.array(litho.interp_dtab_ftab_data(self.dtabs[jj], hst1pass['X'][selection].value,
                                                                     hst1pass['Y'][selection].value - yzp,
                                                                     self.XRef * 2, self.YRef * 2)).T
                        fcorr = np.array(litho.interp_dtab_ftab_data(self.ftabs[jj], hst1pass['X'][selection].value,
                                                                     hst1pass['Y'][selection].value - yzp,
                                                                     self.XRef * 2, self.YRef * 2)).T

                        ## Apply the lithographic and filter mask correction
                        XC -= (dcorr[:, 2] - fcorr[:, 2])
                        YC -= (dcorr[:, 3] - fcorr[:, 3])

                        del dcorr
                        del fcorr

                    if self.make_lithographic_and_filter_mask_corrections and (not self.own_d2imtable):
                        print("USING NON-SIP CORRECTIONS FROM THE FILE HEADER")
                        w = WCS(hdu, hduList)

                        XC, YC = w.det2im(np.array(hst1pass[['X', 'Y']][selection].to_pandas()) - np.array([0, yzp]),
                                          1).T
                        XC -= self.XRef
                        YC -= self.YRef

                    xSize = 5
                    ySize = xSize

                    X, scalerArray = sip.buildModel(XC, YC, pOrder, scalerX=self.scalerX, scalerY=self.scalerY)

                    plotFilename1 = "{0:s}/plot_{1:s}_chip{2:d}_pOrder{3:d}_residualDistribution.pdf".format(outDir,
                                                                                                             rootname,
                                                                                                             chip, pOrder)

                    pp1 = PdfPages(plotFilename1)

                    plotFilename2 = "{0:s}/plot_{1:s}_chip{2:d}_pOrder{3:d}_residualsXY.pdf".format(outDir,
                                                                                                    rootname, chip,
                                                                                                    pOrder)

                    pp2 = PdfPages(plotFilename2)

                    ra0Im = float(hdu.header['CRVAL1'])
                    dec0Im = float(hdu.header['CRVAL2'])

                    ## Initialize shift and rotation
                    if self.use_central_star:
                        centerStar = np.argmin(np.sqrt(XC ** 2 + YC ** 2))
                        sx, sy = xi[centerStar], eta[centerStar]
                        print("CENTRAL_STAR: {:d} {:f} {:f}".format(centerStar, sx, sy))
                    else:
                        xi0, eta0 = self.wcsRef.wcs_world2pix(np.array([ra0Im]), np.array([dec0Im]), 1)
                        sx, sy = xi0[0], eta0[0]

                    if (self.rotate == 'orientat'):
                        roll = np.deg2rad(orientat)
                    elif (self.rotate == 'pa_v3'):
                        roll = np.deg2rad(pa_v3)
                    else:
                        roll = 0.0

                    ## Initialize the coefficients
                    coeffsA = np.zeros(X.shape[1])
                    coeffsB = np.zeros(X.shape[1])

                    coeffsA[1] = 1.0
                    coeffsB[2] = 1.0

                    ## Initialize the reference coordinates
                    xiRef  = deepcopy(xi)
                    etaRef = deepcopy(eta)

                    ## Initialize the raw coordinates
                    xyRaw = np.vstack([XC, YC]).T

                    ## Initialize the indices
                    indices = np.argwhere(selection)

                    if self.sigma_clipping:
                        weights = np.ones(XC.size)
                    else:
                        ## Initialize the weights using the match residuals
                        ## weights = np.ones(XC.size)
                        residuals = np.array([delX[selection], delY[selection]]).T

                        ## Use the weights to estimate the mean and covariance matrix of the residual distribution
                        mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(residuals, np.ones(residuals.shape[0]))

                        weights = stat.wdecay(stat.getMahalanobisDistances(residuals, mean, np.linalg.inv(cov)))

                    uncerts = np.zeros_like(weights)

                    previousWeightSum = np.sum(weights)

                    ## IF we want to have individual zero points for each chip we initialize the container for shifts
                    ## and rolls here
                    if self.individualZP:
                        dxs, dys, rolls, coeffsAs, coeffsBs = [], [], [], [], []

                    nIterTotal = 0
                    weightSum  = np.inf
                    stop_outer = False
                    for iteration in range(N_ITER_OUTER):
                        if not stop_outer:
                            ## For individual zero point OR this is the bottom chip (CHIP = 2), we transform the
                            ## sky coordinates onto the UV frame
                            if (self.individualZP or (chip == 2)):
                                dxs.append(sx)
                                dys.append(sy)
                                rolls.append(roll)
                                coeffsAs.append(coeffsA)
                                coeffsBs.append(coeffsB)

                                xiRef, etaRef = coords.shift_rotate_coords(xiRef, etaRef, sx, sy, roll)
                            else:
                                ## For single zero point AND it's the top chip (CHIP == 1), we use the values
                                ## from the bottom chip to repeatedly transform the sky frame into the
                                ## UV frame
                                for (sx, sy, roll) in zip(dxs, dys, rolls):
                                    xiRef, etaRef = coords.shift_rotate_coords(xiRef, etaRef, sx, sy, roll)

                            for iteration2 in range(N_ITER_INNER):
                                nIterTotal += 1

                                ## Initialize the linear regression
                                reg = linear_model.LinearRegression(fit_intercept=False, copy_X=False)

                                reg.fit(X, xiRef / self.scalerX, sample_weight=weights)

                                coeffsA = reg.coef_ * self.scalerX / scalerArray

                                reg.fit(X, etaRef / self.scalerY, sample_weight=weights)

                                coeffsB = reg.coef_ * self.scalerY / scalerArray

                                xiPred  = np.matmul(X * scalerArray, coeffsA)
                                etaPred = np.matmul(X * scalerArray, coeffsB)

                                ## Residuals already in pixel and in image axis
                                residualsXi  = xiRef - xiPred
                                residualsEta = etaRef - etaPred

                                rmsXi  = np.sqrt(np.average(residualsXi ** 2, weights=weights))
                                rmsEta = np.sqrt(np.average(residualsEta ** 2, weights=weights))

                                residuals = np.vstack([residualsXi, residualsEta]).T

                                if self.sigma_clipping:
                                    mean, cov = stat.estimateMeanAndCovarianceMatrix(residuals)
                                else:
                                    ## Use the weights to estimate the mean and covariance matrix of the residual
                                    ## distribution
                                    mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(residuals, weights)
                                try:
                                    ## Calculate the Mahalanobis Distance, i.e. standardized distance
                                    ## from the center of the gaussian distribution
                                    z = stat.getMahalanobisDistances(residuals, mean, np.linalg.pinv(cov))
                                except np.linalg.LinAlgError:
                                    print("{0:s} HAS A SINGULAR MATRIX: BREAKING OFF ITERATION...".format(rootname))
                                    break

                                if self.sigma_clipping:
                                    retain_this = z <= self.n_sigma
                                    weights = np.zeros_like(retain_this)
                                    weights[retain_this] = 1.0
                                else:
                                    ## We now use the z statistics to re-calculate the weights
                                    weights = stat.wdecay(z)

                                ## What we now call 'retained' are those stars with full weight
                                retained0 = weights >= 1.0

                                ## We have non-full weight stars but non-zero weights
                                nonFull = (~retained0) & (weights > 0)

                                ## Finally those stars with zero weights
                                rejected = weights <= 0

                                weightSum = np.sum(weights)

                                weightSumDiff = np.abs(weightSum - previousWeightSum) / weightSum

                                ## Assign the current weight summation for the next iteration
                                previousWeightSum = weightSum

                                print(rootname, k, pOrder, iteration + 1, iteration2 + 1,
                                      '{0:.3e} {1:.3e} {2:.3e}'.format(dxs[-1], dys[-1], rolls[-1]),
                                      "N_STARS: {0:d}/{1:d}".format(xiRef[~rejected].size, (xi.size)),
                                      "RMS: {0:.6f} {1:.6f}".format(rmsXi, rmsEta), "W_SUM: {0:0.6f}".format(weightSum))

                                fig = plt.figure(figsize=(xSize, ySize), rasterized=True)

                                ax = fig.add_subplot(111)

                                ax.plot(residuals[rejected][:, 0], residuals[rejected][:, 1], '.', markersize=markerSize,
                                        label=r'$w = 0$', color=discardedColor)
                                ax.plot(residuals[nonFull][:, 0], residuals[nonFull][:, 1], '.', markersize=markerSize,
                                        label=r'$0 < w < 1$', color=nonFullColor)
                                ax.plot(residuals[retained0][:, 0], residuals[retained0][:, 1], '.', markersize=markerSize,
                                        label=r'$w = 1$', color=retainedColor)

                                ax.axhline()
                                ax.axvline()

                                xMin1, xMax1 = ax.get_xlim()
                                yMin1, yMax1 = ax.get_ylim()

                                maxRange = np.nanmax(np.abs(np.array([xMin1, xMax1, yMin1, yMax1])))

                                ax.set_xlim(-maxRange, +maxRange)
                                ax.set_ylim(-maxRange, +maxRange)

                                ax.set_aspect('equal')

                                ax.set_xlabel(r'$\Delta U$ [pix]')
                                ax.set_ylabel(r'$\Delta V$ [pix]')

                                ax.xaxis.set_major_locator(ticker.AutoLocator())
                                ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())

                                ax.yaxis.set_major_locator(ticker.AutoLocator())
                                ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

                                ax.legend(frameon=True)

                                ax.set_title(
                                    '{0:s}, {1:s}\n$p$ = {2:d}, iter1 {3:d}, iter2 {4:d}'.format(rootname, chipTitle,
                                                                                                 pOrder, iteration + 1,
                                                                                                 iteration2 + 1))

                                pp1.savefig(fig, bbox_inches='tight', dpi=300)

                                plt.close(fig=fig)

                                ## Plotting residuals
                                xSize2 = 10
                                ySize2 = 0.5 * xSize2

                                nRows2 = 2
                                nCols2 = 2

                                fig2, axes2 = plt.subplots(figsize=(xSize2, ySize2), nrows=nRows2, ncols=nCols2,
                                                           width_ratios=[2, 1], rasterized=True, sharex='col',
                                                           sharey='row')

                                xLabels = [r'$X_{\rm raw}$ [pix]', r'$Y_{\rm raw}$ [pix]']
                                yLabels = [r'$\Delta U$ [pix]', r'$\Delta V$ [pix]']

                                XY0 = np.array([self.X0, self.Y0[0]])

                                xMin = np.array([-2048, -1024])
                                xMax = np.array([+2048, +1024])

                                yMin = +np.inf
                                yMax = -np.inf

                                for axis1 in range(NAXIS):
                                    for axis2 in range(NAXIS):
                                        coordinatesDiscarded = xyRaw[rejected][:, axis2]
                                        residualsDiscarded = residuals[rejected][:, axis1]

                                        coordinatesNonFull = xyRaw[nonFull][:, axis2]
                                        residualsNonFull = residuals[nonFull][:, axis1]

                                        coordinatesRetained = xyRaw[retained0][:, axis2]
                                        residualsRetained = residuals[retained0][:, axis1]

                                        mean = np.nanmean(residuals[retained0][:, axis1])
                                        stdDev = np.nanstd(residuals[retained0][:, axis1])

                                        axes2[axis1, axis2].plot(coordinatesDiscarded, residualsDiscarded, '.',
                                                                 markersize=markerSize, zorder=1, label=r'$w = 0$',
                                                                 color=discardedColor)
                                        axes2[axis1, axis2].plot(coordinatesNonFull, residualsNonFull, '.',
                                                                 markersize=markerSize, zorder=1, label=r'$0 < w < 1$',
                                                                 color=nonFullColor)
                                        axes2[axis1, axis2].plot(coordinatesRetained, residualsRetained, '.',
                                                                 markersize=markerSize, zorder=1, label=r'$w = 1$',
                                                                 color=retainedColor)

                                        axes2[axis1, axis2].axhline(0,
                                                                    color=plt.rcParams['axes.prop_cycle'].by_key()['color'][0],
                                                                    linestyle='--', zorder=2)

                                        axes2[axis1, axis2].axhline(mean, color='r', linestyle='-', zorder=3)

                                        ## xMin, xMax = axes2[axis1,axis2].get_xlim()

                                        resMin = mean - stdDev
                                        resMax = mean + stdDev

                                        yMin = np.nanmin(np.array([yMin, mean - 5.0 * stdDev, np.nanmin(residuals)]))
                                        yMax = np.nanmax(np.array([yMax, mean + 5.0 * stdDev, np.nanmax(residuals)]))

                                        axes2[axis1, axis2].fill_between([xMin[axis2], xMax[axis2]], [resMin, resMin],
                                                                         y2=[resMax, resMax], alpha=0.2, zorder=3)

                                        axes2[axis1, axis2].xaxis.set_major_locator(ticker.MultipleLocator(dX))
                                        axes2[axis1, axis2].xaxis.set_minor_locator(ticker.MultipleLocator(dMX))

                                        axes2[axis1, axis2].yaxis.set_major_locator(ticker.AutoLocator())
                                        axes2[axis1, axis2].yaxis.set_minor_locator(ticker.AutoMinorLocator())

                                        axes2[axis1, axis2].set_xlim(xMin[axis2], xMax[axis2])

                                yMaxMin = np.nanmax(np.abs(np.array([yMin, yMax])))

                                for axis1 in range(NAXIS):
                                    axes2[1, axis1].set_xlabel(xLabels[axis1])
                                    axes2[axis1, 0].set_ylabel(yLabels[axis1])
                                    for axis2 in range(NAXIS):
                                        axes2[axis1, axis2].set_ylim([-yMaxMin, +yMaxMin])

                                ## axes2[0,0].legend()

                                axCommons = plotting.drawCommonLabel('', '', fig2, xPad=0, yPad=0)

                                axCommons.set_title(
                                    '{0:s}, {1:s}, $p$ = {2:d}, iter1 {3:d}, iter2 {4:d}'.format(rootname, chipTitle,
                                                                                                 pOrder, iteration + 1,
                                                                                                 iteration2 + 1))

                                plt.subplots_adjust(wspace=0.05, hspace=0.0)

                                pp2.savefig(fig2, bbox_inches='tight', dpi=300)

                                plt.close(fig=fig2)

                                del reg
                                gc.collect()

                                if (weightSum >= X.shape[1]):
                                    coeffs = np.zeros((coeffsA.size + coeffsB.size))

                                    coeffs[0::2] = coeffsA
                                    coeffs[1::2] = coeffsB
                                else:
                                    print("STOPPING OUTER ITERATION")
                                    stop_outer = True
                                    break

                                ## At the last iteration, re-calculate the shift and rolls
                                ## if ((iteration2+1) == (N_ITER_INNER)):
                                if ((weightSumDiff < 1.e-12) or ((iteration2 + 1) == N_ITER_INNER) or
                                        (weightSum <= (X.shape[1] + 1))):
                                    ## Shift and rotate the reference coordinates using the new
                                    ## zero-th order coefficients and rotation angle
                                    sx, sy = coeffs[0], coeffs[1]

                                    if (self.rotate is not None):
                                        epsilon = np.arctan(coeffs[4] / coeffs[5])

                                        roll = -epsilon
                                    else:
                                        roll = 0.0

                                    break
                                else:
                                    X = X[~rejected]

                                    weights = weights[~rejected]

                                    xiRef = xiRef[~rejected]
                                    etaRef = etaRef[~rejected]

                                    xyRaw = xyRaw[~rejected]

                                    indices = indices[~rejected]

                            if (self.detectorName == 'WFC') and (not (self.individualZP or (chip == 2))):
                                break

                    if (self.individualZP or (chip == 2)):
                        linearTransformFilename = "{0:s}/linearTransform_{1:s}_chip{2:d}_pOrder{3:d}.csv".format(outDir,
                                                                                                                 rootname,
                                                                                                                 chip,
                                                                                                                 pOrder)

                        linear_transform_columns = ['dx', 'dy', 'rotation']

                        for ppp in range(sip.getUpperTriangularMatrixNumberOfElements(pOrder+1)):
                            i, j = sip.getCantorPair(ppp)
                            for axis in range(NAXIS):
                                linear_transform_columns.append('{0:s}_{1:d}_{2:d}'.format(
                                    acsconstants.COEFF_LABELS[axis], i, j))

                        linear_transform_data = {column: [] for column in linear_transform_columns}

                        linear_transform_data ['dx'] = dxs
                        linear_transform_data ['dy'] = dys
                        linear_transform_data ['rotation'] = rolls

                        for thisA, thisB in zip(coeffsAs, coeffsBs):
                            for ppp in range(sip.getUpperTriangularMatrixNumberOfElements(pOrder + 1)):
                                i, j = sip.getCantorPair(ppp)

                                linear_transform_data['A_{}_{}'.format(i, j)].append(thisA[ppp])
                                linear_transform_data['B_{}_{}'.format(i, j)].append(thisB[ppp])

                        df_linear = pd.DataFrame(data=linear_transform_data)

                        df_linear.to_csv(linearTransformFilename, index=True)

                    ## Now that we have the coefficients, we repeat the model building for ALL objects in the chip
                    selection = (hst1pass['k'] == k)

                    hasRefStar = (hst1pass['refCatIndex'] >= 0)

                    refStarIdx = hst1pass[selection]['refCatIndex'].value

                    uRef = self.refCat.iloc[refStarIdx]['xt'] / vaFactor
                    vRef = self.refCat.iloc[refStarIdx]['yt'] / vaFactor

                    XC = hst1pass['X'][selection] - self.X0
                    YC = hst1pass['Y'][selection] - self.Y0[jj]

                    XCorners = np.array([0.5, 0.5, naxis1+0.5, naxis1+0.5, 0.5])
                    YCorners = np.array([0.5, naxis2+0.5, naxis2+0.5, 0.5, 0.5])

                    if ((self.detectorName == 'WFC') and self.make_lithographic_and_filter_mask_corrections
                            and self.own_d2imtable):
                        dcorr = np.array(litho.interp_dtab_ftab_data(self.dtabs[jj], hst1pass['X'][selection].value,
                                                                     hst1pass['Y'][selection].value - yzp,
                                                                     self.XRef * 2, self.YRef * 2)).T
                        fcorr = np.array(litho.interp_dtab_ftab_data(self.ftabs[jj], hst1pass['X'][selection].value,
                                                                     hst1pass['Y'][selection].value - yzp,
                                                                     self.XRef * 2, self.YRef * 2)).T

                        ## Apply the lithographic mask correction
                        XC -= (dcorr[:, 2] - fcorr[:, 2])
                        YC -= (dcorr[:, 3] - fcorr[:, 3])

                        ## Repeat for the corners
                        dcorr = np.array(litho.interp_dtab_ftab_data(self.dtabs[jj], XCorners, YCorners,
                                                                     self.XRef * 2, self.YRef * 2)).T
                        fcorr = np.array(litho.interp_dtab_ftab_data(self.ftabs[jj], XCorners, YCorners,
                                                                     self.XRef * 2, self.YRef * 2)).T

                        ## Apply the lithographic mask correction
                        XCorners -= (dcorr[:, 2] - fcorr[:, 2])
                        YCorners -= (dcorr[:, 3] - fcorr[:, 3])

                    if self.make_lithographic_and_filter_mask_corrections and (not self.own_d2imtable):
                        print("USING NON-SIP CORRECTIONS FROM THE FILE HEADER")
                        w = WCS(hdu, hduList)

                        XC, YC = w.det2im(np.array(hst1pass[['X', 'Y']][selection].to_pandas()) - np.array([0, yzp]),
                                          1).T
                        XC -= self.XRef
                        YC -= self.YRef

                        ## Repeat for the corners
                        XCorners, YCorners = w.det2im(np.vstack([XCorners, YCorners]).T, 1).T

                    ## Apply the zero points to the corner points
                    XCorners -= self.XRef
                    YCorners -= self.YRef

                    X, scalerArray = sip.buildModel(XC, YC, pOrder, scalerX=self.scalerX, scalerY=self.scalerY)

                    XXCorners, _ = sip.buildModel(XCorners, YCorners, pOrder, scalerX=self.scalerX,
                                                  scalerY=self.scalerY)

                    for iiii in range(len(dxs)):
                        sx   = dxs[iiii]
                        sy   = dys[iiii]
                        roll = rolls[iiii]

                        uRef, vRef = coords.shift_rotate_coords(uRef, vRef, sx, sy, roll)

                    uPred = np.matmul(X * scalerArray, coeffs[0::2])
                    vPred = np.matmul(X * scalerArray, coeffs[1::2])

                    hst1pass['uPred'][selection] = uPred
                    hst1pass['vPred'][selection] = vPred
                    hst1pass['uRef'][selection] = uRef
                    hst1pass['vRef'][selection] = vRef
                    hst1pass['du'][selection] = uRef - uPred
                    hst1pass['dv'][selection] = vRef - vPred
                    hst1pass['retained'][indices] = True
                    hst1pass['weights'][indices.flatten()] = weights.flatten()

                    ## Assign NaNs to values of non-reference stars
                    hst1pass['uRef'][selection & ~hasRefStar] = np.nan
                    hst1pass['vRef'][selection & ~hasRefStar] = np.nan
                    hst1pass['du'][selection & ~hasRefStar] = np.nan
                    hst1pass['dv'][selection & ~hasRefStar] = np.nan

                    pp1.close()

                    print("Residual 2d distribution plots saved to {0:s}".format(plotFilename1))

                    pp2.close()

                    print("Residual XY-distribution plots saved to {0:s}".format(plotFilename2))

                    ## We are now going to extract the A and B coefficients that we have solved and transform (rotate,
                    ## shear, skew) them back into the detector frame reference. This is called the CX and CY
                    ## coefficients, which perform the correction in the XY detector frame, rather than in the V2-V3
                    ## focal plane frame.

                    ## Extract the linear matrix that perform the affine transform from XY detector frame into V2-V3
                    ## focal plane frame.
                    CX, CY, R = sip.getCXCYCoeffsFromABCoeffs(coeffs[0::2], coeffs[1::2])

                    ## Now we calculate the SIP-corrected coordinates and store them in the table
                    hst1pass['xCorr'][selection] = ((X * scalerArray) @ CX).flatten()
                    hst1pass['yCorr'][selection] = ((X * scalerArray) @ CY).flatten()

                    ## Do the same for the corners
                    xiCorners  = ((XXCorners * scalerArray) @ CX).flatten()
                    etaCorners = ((XXCorners * scalerArray) @ CY).flatten()

                    ## Finally, we calculate the CD Matrix used to transform the intermediate world coordinate
                    ## We take the reference coordinate to be the CRVAL1,2 in the header and a create a SkyCoord object
                    c0Im = SkyCoord(ra=ra0Im * u.deg, dec=dec0Im * u.deg, frame='icrs')

                    selection0 = (hst1pass['k'] == k) & (hst1pass['q'] > 0) & (hst1pass['q'] <= self.qMax)

                    nStars0 = len(hst1pass['refCatIndex'][selection0].value)

                    selection  = selection0 & (hst1pass['refCatIndex'] >= 0) & hst1pass['retained']
                    refStarIdx = hst1pass['refCatIndex'][selection].value

                    nStars1 = refStarIdx.size

                    XCorr = hst1pass['xCorr'][selection].value
                    YCorr = hst1pass['yCorr'][selection].value

                    ## Calculate the normal coordinates relative to the pqr triad centered on the current CRVAL1,2
                    self.refCat = coords.getNormalCoordinatesInTable(self.refCat, 'xt', 'yt', self.wcsRef,
                                                                     pqr0=self.pqr0)

                    ## The reference coordinates used for regression of the CD matrix is relative to the current
                    ## CRVAL1, CRVAL2 coordinates. No VAFACTOR corrections because we want the CD matrix to transform
                    ## coordinates into sky frame!
                    xiRef  = (self.refCat.iloc[refStarIdx]['xi'].values * u.arcsec).to(u.deg)
                    etaRef = (self.refCat.iloc[refStarIdx]['eta'].values * u.arcsec).to(u.deg)

                    ## Store the reference coordinates back in pixel scale
                    hst1pass['xiRef'][selection] = xiRef.to_value(u.arcsec) / acsconstants.ACS_PLATESCALE.to_value(
                        u.arcsec / u.pix)
                    hst1pass['etaRef'][selection] = etaRef.to_value(u.arcsec) / acsconstants.ACS_PLATESCALE.to_value(
                        u.arcsec / u.pix)

                    ## Calculate the CD Matrix that transform the corrected coordinates
                    ## XCorr, YCorr into normal coordinates Xi, Eta
                    CDMatrix = astro.getCDMatrix(XCorr, YCorr, xiRef.value, etaRef.value,
                                                 weights=hst1pass['weights'][selection].value)

                    ## Replace the CRVAL1, CRVAL2 coordinates using the constants of the CD Matrix
                    c0Im = coords.getCelestialCoordinatesFromNormalCoordinates(CDMatrix[0, 0] * u.deg,
                                                                               CDMatrix[1, 0] * u.deg, c0Im,
                                                                               frame='icrs')

                    ## Apply the CD Matrix to all sources in the chip, in order to obtain the new normal coordinates
                    selectionChip = hst1pass['k'] == k

                    H, _ = sip.buildModel(hst1pass['xCorr'][selectionChip].value,
                                          hst1pass['yCorr'][selectionChip].value,
                                          1)

                    ## Calculate the normal coordinates Xi, Eta and assign them to the table
                    hst1pass['xi'][selectionChip] = (
                                ((H @ CDMatrix[0]) * u.deg) / acsconstants.ACS_PLATESCALE).to_value(u.pix)
                    hst1pass['eta'][selectionChip] = (
                                ((H @ CDMatrix[1]) * u.deg) / acsconstants.ACS_PLATESCALE).to_value(u.pix)

                    ## Calculate the residuals
                    hst1pass['resXi'][selection] = (
                                hst1pass['xi'][selection].value - hst1pass['xiRef'][selection].value)
                    hst1pass['resEta'][selection] = (
                                hst1pass['eta'][selection].value - hst1pass['etaRef'][selection].value)

                    print("CD_MATRIX:")
                    print(CDMatrix)
                    print(hst1pass['resXi', 'resEta'][selection].to_pandas().describe())

                    ## Build the transformation model for the corners
                    HCorners, _ = sip.buildModel(xiCorners, etaCorners, 1)

                    thisCorner = np.vstack([(((HCorners @ CDMatrix[0]) * u.deg) /
                                             acsconstants.ACS_PLATESCALE).to_value(u.pix),
                                            (((HCorners @ CDMatrix[1]) * u.deg) /
                                             acsconstants.ACS_PLATESCALE).to_value(u.pix)])

                    ra0Im, dec0Im = c0Im.ra.value, c0Im.dec.value

                    corners.append(thisCorner)

                    ## Calculate the residuals in the sky plane
                    rmsXi  = np.nan
                    rmsEta = np.nan

                    residual_selection = (np.isfinite(hst1pass['resXi'][selection].value) &
                                          np.isfinite(hst1pass['resEta'][selection].value) &
                                          np.isfinite(hst1pass['weights'][selection].value))

                    if (np.sum(hst1pass['weights'][selection].value) > 0) and (
                            residual_selection[residual_selection].size > 0):
                        rmsXi  = np.sqrt(stat.getWeightedAverage(hst1pass['resXi'][selection].value ** 2,
                                                                 hst1pass['weights'][selection].value))
                        rmsEta = np.sqrt(stat.getWeightedAverage(hst1pass['resEta'][selection].value ** 2,
                                                                 hst1pass['weights'][selection].value))

                    ## Do the same for residuals in the v2-v3 plane
                    rmsX = np.nan
                    rmsY = np.nan

                    residual_selection = (np.isfinite(hst1pass['du'][selection].value) &
                                          np.isfinite(hst1pass['dv'][selection].value) &
                                          np.isfinite(hst1pass['weights'][selection].value))

                    if (np.sum(hst1pass['weights'][selection].value) > 0) and (
                            residual_selection[residual_selection].size > 0):
                        rmsX = np.sqrt(stat.getWeightedAverage(hst1pass['du'][selection].value ** 2,
                                                               hst1pass['weights'][selection].value))
                        rmsY = np.sqrt(stat.getWeightedAverage(hst1pass['dv'][selection].value ** 2,
                                                               hst1pass['weights'][selection].value))

                    self._writeData(rootname, filterName, k, t_acs.tcb.decimalyear, pa_v3, orientat, vaFactor, tExp,
                                    posTarg1, posTarg2, nIterTotal, nStars0, nStars1, rmsX, rmsY, rmsXi, rmsEta,
                                    ra0Im, dec0Im, CDMatrix, coeffs[0::2], coeffs[1::2],
                                    CX.flatten(), CY.flatten(), R)

                    ## Repeat the selection process
                    selection = (hst1pass['k'] == k) & (hst1pass['refCatID'] >= 0) & (hst1pass['q'] > 0) & (
                                hst1pass['q'] <= self.qMax) & (~np.isnan(hst1pass['nAppearances'])) & (
                                            hst1pass['nAppearances'] >= self.min_n_app) & (~np.isnan(matchRes)) & (
                                            matchRes <= self.max_pix_tol)

                    retained = np.zeros(len(hst1pass), dtype=bool)

                    retained[indices] = True

                    image = hdu.data

                    vmin, vmax = ZScaleInterval(contrast=0.10, max_iterations=5).get_limits(image)

                    axes[jjj, 0].imshow(image, cmap=cMap, aspect='equal', vmin=vmin, vmax=vmax, origin='lower',
                                        rasterized=True)

                    xyPosRetained = np.vstack([hst1pass[retained]['X'].value, hst1pass[retained]['Y'].value - yzp]).T

                    aperturesRetained = CircularAperture(xyPosRetained, r=20.0)

                    aperturesRetained.plot(color='#1b9e77', lw=1, alpha=1, ax=axes[jjj,0],
                                           rasterized=True);  ## GREENS are accepted sources

                    xyPosRejected = np.vstack([hst1pass[(~retained) & selection]['X'].value,
                                               hst1pass[(~retained) & selection]['Y'].value - yzp]).T

                    aperturesRejected = CircularAperture(xyPosRejected, r=15.0)

                    aperturesRejected.plot(color='#d95f02', lw=1, alpha=1, ax=axes[jjj,0],
                                           rasterized=True);  ## BROWNS are rejected sources

                    axes[jjj,0].set_title('{0:s} --- {1:s} --- {2:d} --- {3:d} ---  {4:0.3f}'.format(rootname,
                                                                                                     chipTitle, nStars0,
                                                                                                     nStars1,
                                                                                                     float(nStars1) /
                                                                                                     float(nStars0)))

                    axes[jjj,0].xaxis.set_major_locator(ticker.AutoLocator())
                    axes[jjj,0].xaxis.set_minor_locator(ticker.AutoMinorLocator())

                    axes[jjj,0].yaxis.set_major_locator(ticker.AutoLocator())
                    axes[jjj,0].yaxis.set_minor_locator(ticker.AutoMinorLocator())

                    elapsedTime = time.time() - startTime
                    print("FITTING DONE FOR {0:s}.".format(chipTitle), "Elapsed time:", convertTime(elapsedTime))

                fitResultsFilename = '{0:s}/{1:s}_fitResults_pOrder{2:d}.csv'.format(outDir, rootname, pOrder)

                pd.DataFrame(data=self.data).to_csv(fitResultsFilename, index=False, mode='w')

                print("Fit results written to", fitResultsFilename)

                plt.subplots_adjust(wspace=0.0, hspace=0.15)

                axCommons = plotting.drawCommonLabel(xLabel, yLabel, fig1, xPad=20, yPad=15)

                plotFilename3 = "{0:s}/plot_{1:s}_pOrder{2:d}_retainedSources.pdf".format(outDir, rootname,
                                                                                          pOrder)
                fig1.savefig(plotFilename3, bbox_inches='tight', dpi=300)

                print("Image saved to {0:s}".format(plotFilename3))

                plt.close(fig=fig1)

                ## Assign name for each sources in each chip. We first grab the xi, eta from the catalogue.
                xi  = (hst1pass['xi']  * u.pix) * acsconstants.ACS_PLATESCALE
                eta = (hst1pass['eta'] * u.pix) * acsconstants.ACS_PLATESCALE

                ## Find only sources with defined xi and eta. Don't worry if they're crap sources, we'll deal with them
                ## later in the next phase
                argsel = np.argwhere(~np.isnan(xi) & ~np.isnan(eta)).flatten()

                ## Calculate the equatorial coordinates and assign them to the table
                c = coords.getCelestialCoordinatesFromNormalCoordinates(xi[argsel], eta[argsel], self.c0, frame='icrs')

                hst1pass['ra'][argsel] = c.ra.value
                hst1pass['dec'][argsel] = c.dec.value

                ## Based on the equatorial coordinates assign a source ID for each source
                hst1pass['sourceID'][argsel] = astro.generateSourceID(c)

                ## Now we query the Gaia catalogue, if cross_match is set to True. For this we will have different
                ## criteria than before. We now only cross-match sources with 0 < q <= Q_MAX, for these are more likely
                ## to be bona-fide point-sources (i.e. stars).
                if self.cross_match:
                    argsel = np.argwhere(~np.isnan(xi) & ~np.isnan(eta) & (hst1pass['q'] > Q_MIN) & (hst1pass['q'] <= Q_MAX)).flatten()

                    c = SkyCoord(ra=hst1pass['ra'][argsel] * u.deg, dec=hst1pass['dec'][argsel] * u.deg, frame='icrs')

                    self.c_gdrx = self.c_gdrx.apply_space_motion(t_acs)

                    idx, sep, _ = c.match_to_catalog_sky(self.c_gdrx)

                    sep_pix = sep.to(u.mas) / acsconstants.ACS_PLATESCALE

                    selection_gdrx = sep_pix < MAX_SEP

                    ## We now assign a different source ID for sources with known GDR4 stars counterpart
                    hst1pass['sourceID'][argsel[selection_gdrx]] = self.gdrx_id[idx[selection_gdrx]]

                ## Write the final table
                hst1pass.write(outTableFilename, overwrite=True)

                print("Final table written to", outTableFilename)

                ## Calculate the normal coordinates of ALL the reference stars. We calculate the normal coordinates
                ## relative to the normal triad of the reference catalogue's central point...
                self.refCat = coords.getNormalCoordinatesInTable(self.refCat, 'xt', 'yt', self.wcsRef,
                                                                 pqr0=self.pqr0)

                ## ...then we extract the values and convert them to pixels
                xiRef  = (self.refCat['xi'].values  * u.arcsec) / acsconstants.ACS_PLATESCALE.to(u.arcsec / u.pix)
                etaRef = (self.refCat['eta'].values * u.arcsec) / acsconstants.ACS_PLATESCALE.to(u.arcsec / u.pix)

                ## Plot the coordinates and their residuals on a common reference frame
                xSize3 = 12
                ySize3 = 1.0075 * xSize3

                xMin3, xMax3 = -5500, +5500
                yMin3, yMax3 = xMin3, xMax3

                dX3, dMX3 = 2000, 500
                dY3, dMY3 = dX3, dMX3

                resMin = -0.29
                resMax = +0.29
                dRes   = 0.2
                dMRes  = 0.05

                markerSize3 = 8

                fig3, ax3 = plt.subplots(nrows=3, ncols=3, figsize=(xSize3, ySize3), sharex='col', sharey='row',
                                       width_ratios=[1.0, 0.25, 0.25], height_ratios=[0.25, 0.25, 1.0])

                ax3[0,0].set_title(hduList[0].header['ROOTNAME']+' --- '+hduList[0].header['DATE-OBS']+' UT'+hduList[0].header['TIME-OBS'] + ' --- ' + '{0:0.1f} s'.format(float(hduList[0].header['EXPTIME'])))

                ax3[0, 1].set_visible(False)
                ax3[0, 2].set_visible(False)
                ax3[1, 2].set_visible(False)

                print("FINAL RESIDUALS (COMBINED):")
                df_resids = hst1pass.to_pandas()

                selection = (df_resids['refCatIndex'] >= 0) & df_resids['retained']

                print(df_resids.loc[selection, ['resXi', 'resEta']].describe())

                ax3[2,0].plot(xiRef, etaRef, '.', markersize=1, alpha=0.5, color='#fc8d62', zorder=0, rasterized=True)

                sns.scatterplot(data=df_resids[selection], x='resXi', y='resEta', hue='weights', legend=False, ax=ax3[1, 1],
                                s=markerSize3, rasterized=True)

                sns.scatterplot(data=df_resids[selection], x='xi', y='resXi', hue='weights', legend=False, ax=ax3[0, 0],
                                s=markerSize3, rasterized=True)
                sns.scatterplot(data=df_resids[selection], x='xi', y='resEta', hue='weights', legend=False, ax=ax3[1, 0],
                                s=markerSize3, rasterized=True)

                sns.scatterplot(data=df_resids[selection], x='xi', y='eta', hue='weights', legend=True, ax=ax3[2, 0],
                                s=markerSize3, rasterized=True)

                sns.scatterplot(data=df_resids[selection], x='resXi', y='eta', hue='weights', legend=False, ax=ax3[2, 1],
                                s=markerSize3, rasterized=True)
                sns.scatterplot(data=df_resids[selection], x='resEta', y='eta', hue='weights', legend=False, ax=ax3[2, 2],
                                s=markerSize3, rasterized=True)

                for jj, (chipNumber, chipColor) in enumerate(zip(self.chip_numbers, self.chip_colors)):
                    ax3[2, 0].plot(corners[jj][0], corners[jj][1], '-', color=chipColor)

                originPixRef = corners[0][:, 0]
                xAxisPixRef  = corners[0][:, 3]
                yAxisPixRef  = corners[0][:, 1]

                xAxisPixRef = originPixRef + 1.2 * (xAxisPixRef - originPixRef)
                yAxisPixRef = originPixRef + self.yAxisExtendFactor * (yAxisPixRef - originPixRef)

                ax3[2,0].annotate(r'$x$', color='k', xy=originPixRef, xycoords='data', xytext=xAxisPixRef,
                                  textcoords='data', ha='center', va='center',
                                  arrowprops=dict(arrowstyle="<-", color="k"), zorder=5)

                ax3[2,0].annotate(r'$y$', color='k', xy=originPixRef, xycoords='data', xytext=yAxisPixRef,
                                  textcoords='data', ha='center', va='center',
                                  arrowprops=dict(arrowstyle="<-", color="k"), zorder=5)

                resLabels = ['res_xi [pix]', 'res_eta [pix]']

                for axis in range(NAXIS):
                    ax3[2, axis + 1].set_xlabel(resLabels[axis])
                    ax3[axis, 0].set_ylabel(resLabels[axis])

                    ax3[2, axis + 1].xaxis.set_major_locator(ticker.MultipleLocator(dRes))
                    ax3[2, axis + 1].xaxis.set_minor_locator(ticker.MultipleLocator(dMRes))

                    ax3[2, axis + 1].yaxis.set_major_locator(ticker.MultipleLocator(dY3))
                    ax3[2, axis + 1].yaxis.set_minor_locator(ticker.MultipleLocator(dMY3))

                    ax3[axis, 0].xaxis.set_major_locator(ticker.MultipleLocator(dX3))
                    ax3[axis, 0].xaxis.set_minor_locator(ticker.MultipleLocator(dMX3))

                    ax3[axis, 0].yaxis.set_major_locator(ticker.MultipleLocator(dRes))
                    ax3[axis, 0].yaxis.set_minor_locator(ticker.MultipleLocator(dMRes))

                    ax3[2, axis + 1].set_xlim(resMin, resMax)
                    ax3[axis, 0].set_ylim(resMin, resMax)

                    ax3[axis, 0].axhline(y=0, linewidth=1)
                    ax3[2, axis+1].axvline(x=0, linewidth=1)

                ax3[1, 1].xaxis.set_major_locator(ticker.MultipleLocator(dRes))
                ax3[1, 1].xaxis.set_minor_locator(ticker.MultipleLocator(dMRes))
                ax3[1, 1].yaxis.set_major_locator(ticker.MultipleLocator(dRes))
                ax3[1, 1].yaxis.set_minor_locator(ticker.MultipleLocator(dMRes))

                ax3[1, 1].axvline(x=0)
                ax3[1, 1].axhline(y=0)

                ax3[2, 0].axhline(linestyle='--', color='r', y=0, linewidth=1)
                ax3[2, 0].axvline(linestyle='--', color='r', x=0, linewidth=1)

                ax3[2,0].set_xlabel(r'xi [pix]')
                ax3[2,0].set_ylabel(r'eta [pix]')

                for iii in range(3):
                    ax3[iii,0].xaxis.set_major_locator(ticker.MultipleLocator(dX3))
                    ax3[iii,0].xaxis.set_minor_locator(ticker.MultipleLocator(dMX3))

                    ax3[2,iii].yaxis.set_major_locator(ticker.MultipleLocator(dY3))
                    ax3[2,iii].yaxis.set_minor_locator(ticker.MultipleLocator(dMY3))

                ax3[2,0].set_xlim(xMin3, xMax3)
                ax3[2,0].set_ylim(yMin3, yMax3)

                ax3[2,0].set_aspect('equal')

                ax3[2,0].invert_xaxis()

                plt.subplots_adjust(wspace=0.0, hspace=0.0)

                plotFilename3 = "{0:s}/plot_{1:s}_pOrder{2:d}_retainedSources_commonCoordinates.pdf".format(outDir, rootname, pOrder)

                fig3.savefig(plotFilename3, dpi=300, bbox_inches='tight')

                plt.close(fig=fig3)

                elapsedTime0 = time.time() - startTime0
                print("P_ORDER = {0:d} DONE!".format(pOrder), "Elapsed time:", convertTime(elapsedTime0))
            else:
                print("P_ORDER = {0:d}:".format(pOrder), "Skipping analysis because final table exists already!")
        else:
            if np.any(nGoodData <= self.min_n_refstar):
                print(
                    "NOT ENOUGH GOOD-QUALITY REFERENCE STARS IN THE PLATE CATALOGUE. N_REF_STARS = {0} (MININUM {1:d} ON ALL CHIPS)".format(
                        nGoodData, self.min_n_refstar))
            if np.any(refStarRatios <= self.min_refstar_ratio):
                print(
                    "REFERENCE STAR RATIO TOO-LOW COMPARED TO DETECTED STARS IN THE PLATE CATALOGUE. REF_STAR_RATIO = {0} (MINIMUM {1:0.3f} ON ALL CHIPS".format(
                        refStarRatios, self.min_refstar_ratio))

        hduList.close()

        gc.set_threshold(2, 1, 1)
        ## print('Thresholds:', gc.get_threshold())
        ## print('Counts:', gc.get_count())

        del hduList
        del hst1pass
        gc.collect()
        ## print('Counts:', gc.get_count())

        if self.data is not None:
            return pd.DataFrame(data=self.data)
        else:
            return None

    def crossValidateHST1PassFile(self, pOrder, nFolds, hst1passFile, imageFilename, addendumFilename=None,
                                  detectorName='WFC', outDir='.', **kwargs):
        if (addendumFilename is None):
            addendumFilename = hst1passFile.replace('.csv', '_addendum.csv')

        self.detectorName = detectorName
        self._setDetectorParameters()

        hduList = fits.open(imageFilename)

        rootname = hduList[0].header['ROOTNAME']
        tExp = float(hduList[0].header['EXPTIME'])
        tstring = hduList[0].header['DATE-OBS'] + 'T' + hduList[0].header['TIME-OBS']
        t_acs = Time(tstring, scale='ut1', format='fits')

        pa_v3 = float(hduList[0].header['PA_V3'])

        posTarg1 = float(hduList[0].header['POSTARG1'])
        posTarg2 = float(hduList[0].header['POSTARG2'])

        dt = t_acs.tcb.decimalyear - self.tRef0.tcb.decimalyear

        ## We use the observation time, in combination with the proper motions to move
        ## the coordinates into the time
        self.refCat['xt'] = self.refCat['x'].values + self.refCat['pm_x'].values * dt
        self.refCat['yt'] = self.refCat['y'].values + self.refCat['pm_y'].values * dt

        hst1pass = table.hstack([ascii.read(hst1passFile, format='csv'), ascii.read(addendumFilename, format='csv')])

        hst1pass.sort('w')

        okayToProceed, nGoodData, refStarRatios = self._getOkayToProceed(hst1pass)

        print("OKAY TO PROCEED:", okayToProceed)

        textResults = None

        if okayToProceed:
            ## Final table filename
            outTableFilename = '{0:s}/{1:s}_crossValidation_pOrder{2:d}_nFolds{3:d}_resids.csv'.format(
                outDir, rootname, pOrder, nFolds)

            if (not os.path.exists(outTableFilename)):
                startTime0 = time.time()

                ## Save the old match residuals before it is wiped out with nans
                delX = hst1pass['xPred'] - hst1pass['xRef']
                delY = hst1pass['yPred'] - hst1pass['yRef']

                matchRes = np.sqrt(
                    (hst1pass['xPred'] - hst1pass['xRef']) ** 2 + (hst1pass['yPred'] - hst1pass['yRef']) ** 2)

                ## Change the columns with default values
                hst1pass['xPred'] = np.nan
                hst1pass['yPred'] = np.nan
                hst1pass['xRef'] = np.nan
                hst1pass['yRef'] = np.nan
                hst1pass['dx'] = np.nan
                hst1pass['dy'] = np.nan
                hst1pass['retained'] = False
                hst1pass['weights'] = 0.0  ## Final weights for all detected sources in the chip
                hst1pass['xi'] = np.nan
                hst1pass['eta'] = np.nan
                hst1pass['xiRef'] = np.nan
                hst1pass['etaRef'] = np.nan
                hst1pass['resXi'] = np.nan
                hst1pass['resEta'] = np.nan
                hst1pass['ra'] = np.nan
                hst1pass['dec'] = np.nan
                hst1pass['sourceID'] = np.zeros(len(hst1pass), dtype='<U24')

                kf = model_selection.KFold(n_splits=nFolds)

                CVResiduals = []

                for jj, (chip, ver, chipTitle) in enumerate(zip(self.chip_numbers,
                                                                self.header_numbers,
                                                                self.chip_labels)):
                    hdu = hduList['SCI', ver]

                    k = 1
                    if (self.detectorName == 'WFC'):
                        k = int(hdu.header['CCDCHIP'])

                    naxis1 = int(hdu.header['NAXIS1'])
                    naxis2 = int(hdu.header['NAXIS2'])

                    ## Zero point of the y coordinates.
                    if (ver == 1):
                        yzp = 0.0
                    else:
                        yzp += float(naxis2)

                    orientat = Angle(float(hdu.header['ORIENTAT']) * u.deg).wrap_at('360d').value
                    vaFactor = float(hdu.header['VAFACTOR'])

                    selection = (hst1pass['k'] == k) & (hst1pass['refCatIndex'] >= 0) & (hst1pass['q'] > 0) & (
                            hst1pass['q'] <= self.qMax) & (~np.isnan(hst1pass['nAppearances'])) & (
                                        hst1pass['nAppearances'] >= self.min_n_app) & (~np.isnan(matchRes)) & (
                                        matchRes <= self.max_pix_tol)

                    refStarIdx = hst1pass[selection]['refCatIndex'].value

                    nData = len(refStarIdx)

                    print("CHIP:", chipTitle, "P_ORDER:", pOrder, "N_STARS:", nData)

                    xi  = self.refCat.iloc[refStarIdx]['xt'].values / vaFactor
                    eta = self.refCat.iloc[refStarIdx]['yt'].values / vaFactor

                    XC = hst1pass['X'][selection] - self.X0
                    YC = hst1pass['Y'][selection] - self.Y0[jj]

                    if ((self.detectorName == 'WFC') and self.make_lithographic_and_filter_mask_corrections
                            and self.own_d2imtable):
                        dcorr = np.array(litho.interp_dtab_ftab_data(self.dtabs[jj], hst1pass['X'][selection].value,
                                                                     hst1pass['Y'][selection].value - yzp,
                                                                     self.XRef * 2, self.YRef * 2)).T
                        fcorr = np.array(litho.interp_dtab_ftab_data(self.ftabs[jj], hst1pass['X'][selection].value,
                                                                     hst1pass['Y'][selection].value - yzp,
                                                                     self.XRef * 2, self.YRef * 2)).T

                        ## print(dcorr)
                        ## print(fcorr)

                        ## Apply the lithographic and filter mask correction
                        XC -= (dcorr[:, 2] - fcorr[:, 2])
                        YC -= (dcorr[:, 3] - fcorr[:, 3])

                        del dcorr
                        del fcorr

                    if self.make_lithographic_and_filter_mask_corrections and (not self.own_d2imtable):
                        print("USING NON-SIP CORRECTIONS FROM THE FILE HEADER")
                        w = WCS(hdu, hduList)

                        XC, YC = w.det2im(np.array(hst1pass[['X', 'Y']][selection].to_pandas()) - np.array([0, yzp]),
                                          1).T
                        XC -= self.XRef
                        YC -= self.YRef

                    X, scalerArray = sip.buildModel(XC, YC, pOrder, scalerX=self.scalerX, scalerY=self.scalerY,
                                                    bothAxes=True)

                    coeffScaler = np.zeros(X.shape[1])
                    coeffScaler[0::NAXIS] = self.scalerX
                    coeffScaler[1::NAXIS] = self.scalerY

                    ra0Im = float(hdu.header['CRVAL1'])
                    dec0Im = float(hdu.header['CRVAL2'])

                    xi0, eta0 = self.wcsRef.wcs_world2pix(np.array([ra0Im]), np.array([dec0Im]), 1)

                    chipCVResiduals = []

                    for trainIdx, (train_1axis, test_1axis) in enumerate(kf.split(XC)):
                        train = sip.getBothAxesIndices(train_1axis)
                        test  = sip.getBothAxesIndices(test_1axis)
                        print("P_ORDER:", pOrder, "FOLD {0:d}/{1:d}:".format(trainIdx+1, nFolds), train.size, test.size)
                        ## print(train)
                        ## print(test)

                        sx, sy, roll = xi0[0], eta0[0], np.deg2rad(orientat)

                        X_train  = deepcopy(X[train])
                        y_train  = np.zeros(X_train.shape[0])
                        y_scaler = np.zeros_like(y_train)

                        xi_train  = deepcopy(xi[train_1axis])
                        eta_train = deepcopy(eta[train_1axis])

                        y_train[0::NAXIS] = xi_train
                        y_train[1::NAXIS] = eta_train

                        y_scaler[0::NAXIS] = 1.0 / self.scalerX
                        y_scaler[1::NAXIS] = 1.0 / self.scalerY

                        ## Initialize the weights using the match residuals
                        residuals = np.array([delX[selection][train_1axis], delY[selection][train_1axis]]).T

                        ## Use the weights to estimate the mean and covariance matrix of the residual distribution
                        mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(residuals, np.ones(residuals.shape[0]))

                        weights = np.repeat(stat.wdecay(stat.getMahalanobisDistances(residuals, mean, np.linalg.inv(cov))), NAXIS)

                        previousWeightSum = np.sum(weights) / float(NAXIS)

                        ## IF we want to have individual zero points for each chip we initialize the container for shifts
                        ## and rolls here
                        dxs, dys, rolls = [], [], []

                        ## print(X_train.shape, xi_train.shape, eta_train.shape, weights.shape)

                        coeffs = np.zeros(X_train.shape[1])

                        nIterTotal = 0
                        for iteration in range(N_ITER_OUTER):
                            dxs.append(sx)
                            dys.append(sy)
                            rolls.append(roll)

                            xi_train, eta_train = coords.shift_rotate_coords(xi_train, eta_train, sx, sy, roll)

                            y_train[0::2] = xi_train
                            y_train[1::2] = eta_train

                            for iteration2 in range(N_ITER_INNER):
                                nIterTotal += 1

                                nStars = xi_train.size

                                ## Initialize the linear regression
                                reg = linear_model.LinearRegression(fit_intercept=False, copy_X=False)

                                reg.fit(X_train, y_scaler * y_train, sample_weight=weights)

                                coeffs = reg.coef_ * coeffScaler / scalerArray

                                y_pred = (X_train * scalerArray) @ coeffs

                                ## Residuals already in pixel and in image axis
                                residuals = (y_train - y_pred).reshape((-1, NAXIS))

                                ## rmsXi = np.sqrt(np.average(residualsXi ** 2, weights=weights))
                                ## rmsEta = np.sqrt(np.average(residualsEta ** 2, weights=weights))

                                ## Use the weights to estimate the mean and covariance matrix of the residual
                                ## distribution
                                mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(residuals, weights[0::NAXIS])

                                ## Calculate the Mahalanobis Distance, i.e. standardized distance
                                ## from the center of the gaussian distribution
                                try:
                                    z = stat.getMahalanobisDistances(residuals, mean, np.linalg.inv(cov))
                                except np.linalg.LinAlgError:
                                    print("{0:s} HAS A SINGULAR MATRIX: BREAKING OFF ITERATION...".format(rootname))
                                    break

                                ## We now use the z statistics to re-calculate the weights
                                weights = np.repeat(stat.wdecay(z), NAXIS)

                                ## What we now call 'retained' are those stars with full weight
                                retained0 = weights >= 1.0

                                ## We have non-full weight stars but non-zero weights
                                nonFull = (~retained0) & (weights > 0)

                                ## Finally those stars with zero weights
                                rejected = weights <= 0

                                weightSum = np.sum(weights) / float(NAXIS)

                                weightSumDiff = np.abs(weightSum - previousWeightSum) / weightSum

                                ## Assign the current weight summation for the next iteration
                                previousWeightSum = deepcopy(weightSum)

                                ## Don't think we need these printouts
                                '''
                                print(rootname, k, pOrder, iteration + 1, iteration2 + 1,
                                      '{0:.3e} {1:.3e} {2:.3e}'.format(dxs[-1], dys[-1], rolls[-1]),
                                      "N_STARS: {0:d}/{1:d}".format(xi_train[~rejected].size, (xi_train.size)),
                                      "RMS: {0:.6f} {1:.6f}".format(rmsXi, rmsEta), "W_SUM: {0:0.6f}".format(weightSum))
                                ''';
                                del reg
                                gc.collect()

                                ## At the last iteration, re-calculate the shift and rolls
                                ## if ((iteration2+1) == (N_ITER_INNER)):
                                if ((weightSumDiff < 1.e-12) or (iteration2 + 1) == (N_ITER_INNER)):
                                    ## Shift and rotate the reference coordinates using the new
                                    ## zero-th order coefficients and rotation angle
                                    sx, sy = coeffs[0], coeffs[1]
                                    epsilon = np.arctan(coeffs[4] / coeffs[5])

                                    roll = -epsilon

                                    break
                                else:
                                    X_train = X_train[~rejected]

                                    weights = weights[~rejected]

                                    y_train  = y_train[~rejected]
                                    y_scaler = y_scaler[~rejected]

                                    xi_train  = y_train[0::NAXIS]
                                    eta_train = y_train[1::NAXIS]

                        ## Once we have the coefficients, we calculate the residuals on the test set
                        yPred_test = (X[test] * scalerArray) @ coeffs

                        xi_test  = deepcopy(xi[test_1axis])
                        eta_test = deepcopy(eta[test_1axis])
                        for sx, sy, roll in zip(dxs, dys, rolls):
                            xi_test, eta_test = coords.shift_rotate_coords(xi_test, eta_test, sx, sy, roll)

                        ## Residuals already in pixel and in image axis
                        residualsXi_test  = xi_test  - yPred_test[0::NAXIS]
                        residualsEta_test = eta_test - yPred_test[1::NAXIS]

                        residuals_test = np.vstack([residualsXi_test, residualsEta_test]).T

                        ## Use the weights to estimate the mean and covariance matrix of the residual distribution
                        mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(residuals_test,
                                                                               np.ones(residuals_test.shape[0]))

                        weights_test = stat.wdecay(stat.getMahalanobisDistances(residuals_test, mean,
                                                                                np.linalg.inv(cov))).reshape((-1,1))

                        foldIndex = np.full_like(weights_test, trainIdx, dtype=int)

                        chipCVResiduals.append(np.hstack([residuals_test, weights_test, foldIndex]))

                    chipNumber = np.full((XC.size, 1), chip)

                    chipCVResiduals = np.hstack([chipNumber, np.vstack(chipCVResiduals)])

                    CVResiduals.append(chipCVResiduals)

                CVResiduals = np.vstack(CVResiduals)

                df = pd.DataFrame(CVResiduals, columns=['k', 'dx', 'dy', 'weights', 'foldIndex']).astype({'k': 'int', 'foldIndex': 'int'})

                axisNames = ['dx', 'dy']
                CVRMS     = np.zeros(NAXIS)
                RSE       = np.zeros(NAXIS)
                for axis, axisName in enumerate(axisNames):
                    CVRMS[axis] = np.sqrt(stat.getWeightedAverage(df[axisName].values ** 2, df['weights'].values))
                    RSE[axis]   = stat.getRSE(df[axisName].values)

                df.to_csv(outTableFilename, index=False)

                elapsedTime0 = time.time() - startTime0
                print("P_ORDER = {0:d}, N_FOLDS = {1:d}, DONE! CV-RMS = {2}, CV-RSE = {3}. Elapsed time: {4:s}".format(pOrder,
                                                                                                         nFolds,
                                                                                                         CVRMS,
                                                                                                         RSE,
                                                                                                         convertTime(elapsedTime0)))

            return outTableFilename

    def _getOutputDataFrame(self, pOrder):
        n = pOrder + 1

        nParsAxis = sip.getUpperTriangularMatrixNumberOfElements(n)

        columns = ['rootname', 'filter', 'chip', 'time_tcb', 'pa_v3', 'orientat', 'vaFactor', 'tExp', 'posTarg1',
                   'posTarg2', 'nIterTotal', 'nStars0', 'nStars1', 'rmsX', 'rmsY', 'rmsXi', 'rmsEta', 'crval1',
                   'crval2', 'cd11', 'cd12', 'cd21', 'cd22']
        for ppp in range(nParsAxis):
            i, j = sip.getCantorPair(ppp)
            for axis in range(NAXIS):
                coeffName = '{0:s}_{1:d}_{2:d}'.format(acsconstants.COEFF_LABELS[axis], i, j)
                columns.append(coeffName)

        for ppp in range(1, nParsAxis):
            m, n = sip.getMeurerPair(ppp)
            for axis in range(NAXIS):
                coeffName = 'C{0:s}{1:d}{2:d}'.format(acsconstants.AXIS_NAMES[axis].replace(r'$', ''), m, n)
                columns.append(coeffName)

        columns.append('zp')

        return {column:[] for column in columns}

    def _writeData(self, rootname, filterName, chip, tObs, pa_v3, orientat, vaFactor, tExp, posTarg1, posTarg2,
                   nIterTotal, nStars0, nStars1, rmsX, rmsY, rmsXi, rmsEta, ra0Im, dec0Im, CDMatrix, A, B, CX, CY, R):
        self.data['rootname'].append(rootname)
        self.data['filter'].append(filterName)
        self.data['chip'].append(chip)
        self.data['time_tcb'].append(tObs)
        self.data['pa_v3'].append(pa_v3)
        self.data['orientat'].append(orientat)
        self.data['vaFactor'].append(vaFactor)
        self.data['tExp'].append(tExp)
        self.data['posTarg1'].append(posTarg1)
        self.data['posTarg2'].append(posTarg2)
        self.data['nIterTotal'].append(nIterTotal)
        self.data['nStars0'].append(nStars0)
        self.data['nStars1'].append(nStars1)
        self.data['rmsX'].append(rmsX)
        self.data['rmsY'].append(rmsY)
        self.data['rmsXi'].append(rmsXi)
        self.data['rmsEta'].append(rmsEta)
        self.data['crval1'].append(ra0Im)
        self.data['crval2'].append(dec0Im)
        for ii in range(NAXIS):
            for jj in range(NAXIS):
                self.data['cd{}{}'.format(ii + 1, jj + 1)].append(CDMatrix[ii, jj + 1])

        for ppp, (thisA, thisB), in enumerate(zip(A, B)):
            i, j = sip.getCantorPair(ppp)
            self.data['A_{}_{}'.format(i, j)].append(thisA)
            self.data['B_{}_{}'.format(i, j)].append(thisB)

        for p in range(1, 3):
            CX[p] = R[0, p - 1]
            CY[p] = R[1, p - 1]

        for ppp in range(1, CX.size):
            m, n = sip.getMeurerPair(ppp)
            self.data['CX{0:d}{1:d}'.format(m, n)].append(CX[ppp])
            self.data['CY{0:d}{1:d}'.format(m, n)].append(CY[ppp])

        if self.individualZP:
            self.data['zp'].append('individualZP')
        else:
            self.data['zp'].append('singleZP')

    def _setDetectorParameters(self):
        if (self.detectorName == 'WFC'):
            self.n_chips        = acsconstants.N_CHIPS
            self.chip_numbers   = acsconstants.CHIP_NUMBER
            self.header_numbers = acsconstants.HEADER_NUMBER
            self.chip_labels    = acsconstants.WFC_LABELS
            self.chip_colors    = acsconstants.WFC_COLORS

            self.X0 = 2048.00
            self.Y0 = np.array([1024.0, 2048.0 + 1024.0])

            self.XRef = self.X0
            self.YRef = self.Y0[0]

            self.scalerX = 2048.0
            self.scalerY = 1024.0

            self.yAxisExtendFactor = 2.5

        elif (self.detectorName == 'SBC'):
            self.n_chips        = acsconstants.SBC_N_CHIPS
            self.chip_numbers   = acsconstants.SBC_CHIP_NUMBER
            self.header_numbers = acsconstants.SBC_HEADER_NUMBER
            self.chip_labels    = acsconstants.SBC_LABELS
            self.chip_colors    = acsconstants.SBC_COLORS

            self.X0 = 512.0
            self.Y0 = np.array([512.0])

            self.XRef = self.X0
            self.YRef = self.Y0[0]

            self.scalerX = 512.0
            self.scalerY = 512.0

            self.yAxisExtendFactor = 1.2

    def _getOkayToProceed(self, catalogue):
        matchRes = np.sqrt((catalogue['xPred'] - catalogue['xRef']) ** 2 + (catalogue['yPred'] - catalogue['yRef']) ** 2)

        okays = np.zeros(self.chip_numbers.size, dtype='bool')
        nGoodData = np.zeros(self.chip_numbers.size, dtype=int)
        refStarRatios = np.zeros(self.chip_numbers.size, dtype=float)
        for jj, chip in enumerate(self.chip_numbers):
            selectionStar    = ((catalogue['k'] == chip) & (catalogue['q'] > 0) & (catalogue['q'] <= self.qMax))
            selectionRefStar = (selectionStar & (catalogue['refCatIndex'] >= 0) & (~np.isnan(catalogue['nAppearances'])) &
                                (catalogue['nAppearances'] >= self.min_n_app) & (~np.isnan(matchRes)) &
                                (matchRes <= self.max_pix_tol))

            nGoodData[jj] = len(catalogue[selectionRefStar])
            refStarRatios[jj] = float(nGoodData[jj]) / float(len(catalogue[selectionStar]))

            if (nGoodData[jj] > self.min_n_refstar) and (refStarRatios[jj] > self.min_refstar_ratio):
                okays[jj] = True

            print(self.chip_labels[jj], "N_STARS = {}".format(nGoodData[jj]),
                  "REF_STAR_RATIO = {:0.3f}".format(refStarRatios[jj]), "OKAY:", okays[jj])

        del selectionStar
        del selectionRefStar
        gc.collect()

        return np.prod(okays, dtype='bool'), nGoodData, refStarRatios[jj]

class TimeDependentBSplineEstimator(SIPEstimator):
    def __init__(self, tMin, tMax, referenceCatalog, referenceWCS, tRef0, pOrderIndiv, pOrder, kOrder, nKnots,
                 detectorName='WFC', qMax=0.5, min_n_app=3, max_pix_tol=1.0, min_n_refstar=100, min_t_exp=99.0,
                 min_refstar_ratio=0.6, max_pos_targs=0.0, individualZP=True, straight_line_fit=None, tdd_date=2004.5,
                 make_lithographic_and_filter_mask_corrections=True, own_d2imtable=True, cross_match=True):
        super().__init__(referenceCatalog, referenceWCS, tRef0, qMax=qMax, min_n_app=min_n_app, max_pix_tol=max_pix_tol,
                       min_n_refstar=min_n_refstar, min_refstar_ratio=min_refstar_ratio,
                       make_lithographic_and_filter_mask_corrections=make_lithographic_and_filter_mask_corrections,
                       own_d2imtable=own_d2imtable, cross_match=cross_match, individualZP=individualZP)
        self.straight_line_fit = False
        self.tdd_date = None

        self.pOrderIndiv = pOrderIndiv ## Maximum polynomial order that are inferred individually for each image
        self.pOrder      = pOrder      ## Total polynomial orders, including those with time-dependent model
        self.kOrder      = kOrder      ## B-spline order
        self.nKnots      = nKnots      ## Number of knots
        self.tMin        = tMin
        self.tMax        = tMax

        self.detectorName = detectorName
        self._setDetectorParameters()

        if (straight_line_fit is not None):
            self.straight_line_fit = straight_line_fit
            self.tdd_date = tdd_date

        ## These are numbers of parameters PER AXIS! Note the suffix A and B to indicate the axes
        n = self.pOrderIndiv + 1

        self.nParsSIP = sip.getUpperTriangularMatrixNumberOfElements(self.pOrder+1)

        self.indivParsIndices_A = []
        self.indivParsIndices_B = []

        self.nParsIndiv_A = []
        self.nParsIndiv_B = []

        self.straightLinePars_A = []
        self.straightLinePars_B = []

        self.nStraightLinePars_A = []
        self.nStraightLinePars_B = []

        for chipNumber in self.chip_numbers:
            thisIndivParsIndices_A = []
            thisIndivParsIndices_B = []
            if (not ((not self.individualZP) and (self.detectorName == 'WFC') and (chipNumber == 1))):
                for ii in range(n):
                    for jj in range(n - ii):
                        ppp = sip.getUpperTriangularIndex(ii, jj)
                        thisIndivParsIndices_A.append(ppp)
                        thisIndivParsIndices_B.append(ppp)

            if (self.pOrderIndiv < 1) and (not ((not self.individualZP) and (self.detectorName == 'WFC') and (chipNumber == 1))):
                thisIndivParsIndices_A.append(2)

            thisIndivParsIndices_A = np.array(sorted(thisIndivParsIndices_A))
            thisIndivParsIndices_B = np.array(sorted(thisIndivParsIndices_B))

            self.indivParsIndices_A.append(thisIndivParsIndices_A)
            self.indivParsIndices_B.append(thisIndivParsIndices_B)

            self.nParsIndiv_A.append(thisIndivParsIndices_A.size)
            self.nParsIndiv_B.append(thisIndivParsIndices_B.size)

            if self.straight_line_fit:
                self.straightLinePars_A.append(np.array([1], dtype=int))
                self.straightLinePars_B.append(np.array([1], dtype=int))

                self.nStraightLinePars_A.append(1)
                self.nStraightLinePars_B.append(1)
            else:
                self.straightLinePars_A.append(np.array([], dtype=int))
                self.straightLinePars_B.append(np.array([], dtype=int))
                self.nStraightLinePars_A.append(0)
                self.nStraightLinePars_B.append(0)

        self.nParsIndiv_A = np.array(self.nParsIndiv_A)
        self.nParsIndiv_B = np.array(self.nParsIndiv_B)

        self.nStraightLinePars_A = np.array(self.nStraightLinePars_A)
        self.nStraightLinePars_B = np.array(self.nStraightLinePars_B)

        self.splineParsIndices_A = []
        self.splineParsIndices_B = []

        self.nParsSpline_A = []
        self.nParsSpline_B = []

        n = self.pOrder + 1
        for i, chipNumber in enumerate(self.chip_numbers):
            thisSplineParsIndices_A = []
            thisSplineParsIndices_B = []
            for ii in range(n):
                for jj in range(n - ii):
                    ppp = sip.getUpperTriangularIndex(ii, jj)

                    if ((ppp not in self.indivParsIndices_A[i]) and (ppp not in self.straightLinePars_A[i])):
                        thisSplineParsIndices_A.append(ppp)
                    if ((ppp not in self.indivParsIndices_B[i]) and (ppp not in self.straightLinePars_B[i])):
                        thisSplineParsIndices_B.append(ppp)

            thisSplineParsIndices_A = np.array(sorted(thisSplineParsIndices_A))
            thisSplineParsIndices_B = np.array(sorted(thisSplineParsIndices_B))

            self.splineParsIndices_A.append(thisSplineParsIndices_A)
            self.splineParsIndices_B.append(thisSplineParsIndices_B)

            self.nParsSpline_A.append(thisSplineParsIndices_A.size)
            self.nParsSpline_B.append(thisSplineParsIndices_B.size)

        self.nParsSpline_A = np.array(self.nParsSpline_A)
        self.nParsSpline_B = np.array(self.nParsSpline_B)

        ## self.nParsSpline_A = sip.getUpperTriangularMatrixNumberOfElements(self.pOrder + 1) - self.nParsIndiv_A
        ## self.nParsSpline_B = sip.getUpperTriangularMatrixNumberOfElements(self.pOrder + 1) - self.nParsIndiv_B

        self.nParsK = self.nKnots + self.kOrder  ## Number of B-spline parameters include constant parameter (zero point)

        print("INDIVIDUAL PARAMETER INDICES A:")
        for jjj, chipLabel in enumerate(self.chip_labels):
            print("{:13s}: {} {}".format(chipLabel, self.indivParsIndices_A[jjj], self.nParsIndiv_A[jjj]))
        print("INDIVIDUAL PARAMETER INDICES B:")
        for jjj, chipLabel in enumerate(self.chip_labels):
            print("{:13s}: {} {}".format(chipLabel, self.indivParsIndices_B[jjj], self.nParsIndiv_B[jjj]))
        if self.straight_line_fit:
            print("STRAIGHT LINE PARAMETER INDICES A:")
            for jjj, chipLabel in enumerate(self.chip_labels):
                print("{:13s}: {} {}".format(chipLabel, self.straightLinePars_A[jjj],
                                             self.nStraightLinePars_A[jjj]))
            print("STRAIGHT LINE PARAMETER INDICES B:")
            for jjj, chipLabel in enumerate(self.chip_labels):
                print("{:13s}: {} {}".format(chipLabel, self.straightLinePars_B[jjj],
                                             self.nStraightLinePars_B[jjj]))
        print("SPLINE PARAMETER INDICES A:")
        for jjj, chipLabel in enumerate(self.chip_labels):
            print("{:13s}: {} {}".format(chipLabel, self.splineParsIndices_A[jjj], self.nParsSpline_A[jjj]))
        print("SPLINE PARAMETER INDICES B:")
        for jjj, chipLabel in enumerate(self.chip_labels):
            print("{:13s}: {} {}".format(chipLabel, self.splineParsIndices_B[jjj], self.nParsSpline_B[jjj]))
        print("TDD_DATE:", self.tdd_date)
        print("K_ORDER AND NUMBER OF KNOTS:", self.kOrder, self.nKnots)
        print("NUMBER OF B-SPLINE PARAMETERS (PER COEFFICIENT):", self.nParsK)

        self.tKnot  = np.linspace(self.tMin, self.tMax, self.nKnots, endpoint=True)
        self.dtKnot = self.tKnot[1] - self.tKnot[0]

        self.min_t_exp     = min_t_exp
        self.max_pos_targs = max_pos_targs

    def estimateTimeDependentBSplineCoefficients(self, hst1passFiles, imageFilenames, outDir='.', makePlots=True,
                                                 saveIntermediateResults=True, nCPUs=None, detectorName='WFC', **kwargs):

        startTimeAll = time.time()

        self.detectorName = detectorName
        self._setDetectorParameters()

        print("DETECTOR:", self.detectorName)
        '''
        print(self.n_chips, self.chip_numbers, self.header_numbers, self.chip_labels,
              self.X0, self.Y0, self.XRef, self.YRef, self.scalerX, self.scalerY)
        ''';

        self.nOkay    = 0
        self.nDataAll = np.zeros(self.n_chips, dtype=int)

        self.okayIDs = []

        self.plateIDAll = []
        self.indicesAll = []

        self.tAll = []
        self.dtAll = []

        self.rootnamesAll = []

        self.xiAll = []
        self.etaAll = []

        self.XpAll_A   = []
        self.XtddAll_A = []
        self.XkpAll_A  = []

        self.XpAll_B   = []
        self.XtddAll_B = []
        self.XkpAll_B  = []

        self.xyRawAll = []

        self.dxAll = []
        self.dyAll = []
        self.rollAll = []

        self.nDataImages = []

        self.rootnames = []
        self.XtAll = []
        self.tObs  = []

        XAll_A = []
        XAll_B = []

        self.matchResAll = []

        startTime = time.time()

        indivDataFilenames    = []
        straightLineFilenames = []
        modelCoeffsFilenames  = []
        outTableFilenames     = []

        okays = []

        for chip in self.chip_numbers:
            indivDataFilename = '{0:s}/individualCoefficients_chip{1:d}_tMin{2:0.4f}_tMax{3:0.4f}_FINAL.csv'.format(
                outDir, chip, self.tMin, self.tMax)

            modelCoeffsFilename = '{0:s}/splineCoefficients_chip{1:d}_tMin{2:0.4f}_tMax{3:0.4f}_FINAL.csv'.format(
                outDir, chip, self.tMin, self.tMax)

            outTableFilename = "{0:s}/resids_chip{1:d}_pOrder{2:d}_kOrder{3:d}_nKnots{4:d}_FINAL.csv".format(outDir,
                                                                                                             chip,
                                                                                                             self.pOrder,
                                                                                                             self.kOrder,
                                                                                                             self.nKnots)

            indivDataFilenames.append(indivDataFilename)
            modelCoeffsFilenames.append(modelCoeffsFilename)
            outTableFilenames.append(outTableFilename)

            if self.straight_line_fit:
                straightLineFilename = '{0:s}/straightLineCoefficients_chip{1:d}_tMin{2:0.4f}_tMax{3:0.4f}_FINAL.csv'.format(
                    outDir, chip, self.tMin, self.tMax)
                straightLineFilenames.append(straightLineFilename)

            if (os.path.exists(indivDataFilename) and os.path.exists(modelCoeffsFilename) and
                    os.path.exists(outTableFilename)):
                okays.append(True)
            else:
                okays.append(False)

            self.plateIDAll.append([])
            self.indicesAll.append([])
            self.tAll.append([])
            self.dtAll.append([])
            self.rootnamesAll.append([])

            self.xiAll.append([])
            self.etaAll.append([])

            self.XpAll_A.append([])
            self.XpAll_B.append([])
            self.XtddAll_A.append([])
            self.XtddAll_B.append([])
            self.XkpAll_A.append([])
            self.XkpAll_B.append([])

            self.xyRawAll.append([])

            self.dxAll.append([])
            self.dyAll.append([])
            self.rollAll.append([])

            self.nDataImages.append([])

            self.matchResAll.append([])

            XAll_A.append([])
            XAll_B.append([])

        proceed = ~np.prod(np.array(okays, dtype=bool), dtype=bool)

        if proceed:
            print("READING FILES...")
            self.scalerArray           = np.ones(self.nParsSIP)
            self.selectedHST1PassFiles = []
            self.selectedImageFiles    = []
            if (nCPUs is not None):
                argumentList = [(i, hst1passFile, imageFilename) for i, (hst1passFile, imageFilename) in
                                enumerate(zip(hst1passFiles, imageFilenames))]

                nJobs = len(argumentList)

                print("NUMBER OF CPUS:", nCPUs)
                print("NUMBER OF JOBS:", nJobs)

                pool = mp.Pool(min(nCPUs, nJobs))

                _ = pool.starmap_async(self._processFile, argumentList)

                pool.close()

                pool.join()
            else:
                for i, (hst1passFile, imageFilename) in enumerate(zip(hst1passFiles, imageFilenames)):
                    self._processFile(i, hst1passFile, imageFilename)

            print()
            print("NUMBER OF SELECTED FILES:", self.nOkay)

            self.okayIDs = np.array(self.okayIDs)

            self.nDataImages = np.array(self.nDataImages)

            self.rootnames = np.array(self.rootnames)
            self.XtAll     = np.vstack(self.XtAll)
            self.tObs      = np.array(self.tObs)

            gc.set_threshold(2, 1, 1)

            scalerArrayAll_A = []
            scalerArrayAll_B = []

            for jjj, chip in enumerate(self.chip_numbers):
                self.xiAll[jjj]  = np.hstack(self.xiAll[jjj])
                self.etaAll[jjj] = np.hstack(self.etaAll[jjj])

                self.plateIDAll[jjj]   = np.hstack(self.plateIDAll[jjj])
                self.indicesAll[jjj]   = np.hstack(self.indicesAll[jjj])
                self.tAll[jjj]         = np.hstack(self.tAll[jjj])
                self.dtAll[jjj]         = np.hstack(self.dtAll[jjj])
                self.rootnamesAll[jjj] = np.hstack(self.rootnamesAll[jjj])

                self.dxAll[jjj]   = np.hstack(self.dxAll[jjj])
                self.dyAll[jjj]   = np.hstack(self.dyAll[jjj])
                self.rollAll[jjj] = np.hstack(self.rollAll[jjj])

                if (len(self.XpAll_A[jjj]) > 0):
                    if (len(self.XtddAll_A[jjj]) > 0):
                        XAll_A[jjj] = sparse.hstack([sparse.block_diag(self.XpAll_A[jjj], format='csr'),
                                                     sparse.vstack(self.XtddAll_A[jjj]),
                                                     sparse.vstack(self.XkpAll_A[jjj])]).tocsr()
                    else:
                        XAll_A[jjj] = sparse.hstack([sparse.block_diag(self.XpAll_A[jjj], format='csr'),
                                                     sparse.vstack(self.XkpAll_A[jjj])]).tocsr()
                else:
                    if (len(self.XtddAll_A[jjj]) > 0):
                        XAll_A[jjj] = sparse.hstack([sparse.vstack(self.XtddAll_A[jjj]),
                                                     sparse.vstack(self.XkpAll_A[jjj])]).tocsr()
                    else:
                        XAll_A[jjj] = sparse.vstack(self.XkpAll_A[jjj]).tocsr()

                if (len(self.XpAll_B[jjj]) > 0):
                    if (len(self.XtddAll_B[jjj]) > 0):
                        XAll_B[jjj] = sparse.hstack([sparse.block_diag(self.XpAll_B[jjj], format='csr'),
                                                     sparse.vstack(self.XtddAll_B[jjj]),
                                                     sparse.vstack(self.XkpAll_B[jjj])]).tocsr()
                    else:
                        XAll_B[jjj] = sparse.hstack([sparse.block_diag(self.XpAll_B[jjj], format='csr'),
                                                     sparse.vstack(self.XkpAll_B[jjj])]).tocsr()
                else:
                    if (len(self.XtddAll_B[jjj]) > 0):
                        XAll_B[jjj] = sparse.hstack([sparse.vstack(self.XtddAll_B[jjj]),
                                                     sparse.vstack(self.XkpAll_B[jjj])]).tocsr()
                    else:
                        XAll_B[jjj] = sparse.vstack(self.XkpAll_B[jjj]).tocsr()

                ## print(jjj, acsconstants.CHIP_NUMBER[jjj], XAll_A[jjj].shape, XAll_B[jjj].shape, XAll_A[jjj].format)
                ## print(sparse.vstack(self.XtddAll_A[jjj]))
                ## print(sparse.vstack(self.XtddAll_B[jjj]))

                self.xyRawAll[jjj] = np.vstack(self.xyRawAll[jjj])

                self.matchResAll[jjj] = np.vstack(self.matchResAll[jjj])

                self.XpAll_A[jjj]  = None
                self.XpAll_B[jjj]  = None
                self.XkpAll_A[jjj] = None
                self.XkpAll_B[jjj] = None
                self.XtddAll_A[jjj] = None
                self.XtddAll_B[jjj] = None


            del self.XpAll_A
            del self.XkpAll_A
            del self.XpAll_B
            del self.XkpAll_B
            del self.XtddAll_A
            del self.XtddAll_B
            gc.collect()

            elapsedTime = time.time() - startTime
            print("READING DATA AND BUILDING MODEL DONE! Elapsed time:", convertTime(elapsedTime))

            if makePlots:
                xSize1 = 12
                ySize1 = 0.25 * xSize1

                xMin, xMax = np.inf, -np.inf
                yMin, yMax = 0.0, 1.1

                dY, dMY = 0.5, 0.1

                xLabel2 = r'Time [yr]'

                ## This is the grid of plotting points
                nPointsGrid = 1001

                tPlot = np.linspace(self.tMin - self.kOrder * self.dtKnot, self.tMax + self.kOrder * self.dtKnot,
                                    nPointsGrid, endpoint=True)

                nSplines = self.tKnot.size + self.kOrder - 1
                tKnotSpl = np.linspace(self.tKnot[0] - self.kOrder * self.dtKnot, self.tKnot[-1] + self.kOrder * self.dtKnot,
                                       self.nKnots + 2 * self.kOrder, endpoint=True)

                xMin = min(xMin, self.tMin - self.kOrder * self.dtKnot - 0.25 * self.dtKnot)
                xMax = max(xMax, self.tMax + self.kOrder * self.dtKnot + 0.25 * self.dtKnot)

                nonZeroSplines = []
                BSplines = []

                prop_cycle = plt.rcParams['axes.prop_cycle']
                colors = prop_cycle.by_key()['color']

                knotColors = ['#b2df8a', '#a6cee3']

                fig1 = plt.figure(figsize=(xSize1, ySize1))

                ax1 = fig1.add_subplot(111)

                ## for knot in range(-kOrder, tT.size - 2 * kOrder - 1):
                for ii in range(nSplines):
                    b = interpolate.BSpline.basis_element(tKnotSpl[ii:ii + self.kOrder + 2], extrapolate=False)

                    BSpline = b(tPlot)

                    nonZero = BSpline > 0

                    color = colors[ii % len(colors)]

                    ax1.plot(tPlot[nonZero], BSpline[nonZero], '-', color=color)

                    nonZeroSplines.append(nonZero)
                    BSplines.append(BSpline)

                for ii in range(1, self.XtAll.shape[1]):
                    nonZero = self.XtAll[:, ii] > 0

                    color = colors[(ii - 1) % len(colors)]

                    ax1.plot(self.tObs[nonZero], self.XtAll[nonZero, ii], '.', color=color, rasterized=True)

                for ii in range(self.tKnot.size):
                    ax1.axvline(self.tKnot[ii], linewidth=1, linestyle='-', color=knotColors[0])

                ax1.set_xlim(xMin, xMax)
                ax1.xaxis.set_major_locator(ticker.AutoLocator())
                ax1.xaxis.set_minor_locator(ticker.AutoMinorLocator())

                ax1.set_ylim(yMin, yMax)
                ax1.yaxis.set_major_locator(ticker.MultipleLocator(dY))
                ax1.yaxis.set_minor_locator(ticker.MultipleLocator(dMY))

                ax1.set_xlabel(xLabel2);
                ax1.set_ylabel(r'$B_{i,k}(t)$');

                plotFilename1 = "{0:s}/plot_BSplines_vs_time_kOrder{1:d}.pdf".format(outDir, self.kOrder)

                fig1.savefig(plotFilename1, bbox_inches='tight')

                print("B-Spline plot saved to {0:s}".format(plotFilename1))

                plt.close(fig=fig1)

            self.nImages = self.nOkay

            scalerArrayAll_A = []
            scalerArrayAll_B = []

            for jjj, chip in enumerate(self.chip_numbers):
                P_A = self.nImages * self.nParsIndiv_A[jjj] + N_PARS_TDD * self.nStraightLinePars_A[jjj] + self.nParsK * self.nParsSpline_A[jjj]
                P_B = self.nImages * self.nParsIndiv_B[jjj] + N_PARS_TDD * self.nStraightLinePars_B[jjj] + self.nParsK * self.nParsSpline_B[jjj]

                print("CHIP {}:".format(chip))
                print("P_A = {0:d}".format(P_A))
                print("P_B = {0:d}".format(P_B))
                print("N =", self.nDataAll[jjj])

                thisScalerArrayAll_A = np.zeros(P_A)
                thisScalerArrayAll_B = np.zeros(P_B)

                if (self.nParsIndiv_A[jjj] > 0):
                    thisScalerArrayAll_A[:self.nImages * self.nParsIndiv_A[jjj]]  = np.tile(
                        self.scalerArray[self.indivParsIndices_A[jjj]], self.nImages)

                if (self.nStraightLinePars_A[jjj] > 0):
                    start = self.nImages * self.nParsIndiv_A[jjj]
                    end   = start + N_PARS_TDD * self.nStraightLinePars_A[jjj]
                    thisScalerArrayAll_A[start:end] = np.repeat(self.scalerArray[self.straightLinePars_A[jjj]],
                                                                N_PARS_TDD)

                thisScalerArrayAll_A[-self.nParsK * self.nParsSpline_A[jjj]:] = np.repeat(
                    self.scalerArray[self.splineParsIndices_A[jjj]], self.nParsK)

                if (self.nParsIndiv_B[jjj] > 0):
                    thisScalerArrayAll_B[:self.nImages * self.nParsIndiv_B[jjj]]  = np.tile(
                        self.scalerArray[self.indivParsIndices_B[jjj]], self.nImages)

                if (self.nStraightLinePars_B[jjj] > 0):
                    start = self.nImages * self.nParsIndiv_B[jjj]
                    end   = start + N_PARS_TDD * self.nStraightLinePars_B[jjj]
                    thisScalerArrayAll_B[start:end] = np.repeat(self.scalerArray[self.straightLinePars_B[jjj]],
                                                                N_PARS_TDD)

                thisScalerArrayAll_B[-self.nParsK * self.nParsSpline_B[jjj]:] = np.repeat(
                    self.scalerArray[self.splineParsIndices_B[jjj]], self.nParsK)

                scalerArrayAll_A.append(thisScalerArrayAll_A)
                scalerArrayAll_B.append(thisScalerArrayAll_B)

            print("N_PARS_K = {0:d} (K_ORDER = {1:d}, N_KNOTS = {2:d})".format(self.nParsK, self.kOrder, self.nKnots))

            N_ITER_OUTER = 20
            N_ITER_INNER = 100

            markerSize = 0.1

            ## Plotting detected sources
            xSize1 = 12
            ySize1 = xSize1

            nRows = 2
            nCols = 1

            cMap = 'Greys'

            dX, dMX = 1000, 200
            dY, dMY = 500, 100

            xLabel, yLabel = r'$X$ [pix]', r'$Y$ [pix]'

            ## Plotting residuals
            xSize2 = 10
            ySize2 = 0.5 * xSize2

            nRows2 = 2
            nCols2 = 2

            retainedColor = 'k'
            nonFullColor = '#fc8d59'  ## Orange
            discardedColor = 'r'

            startTime = time.time()

            for jjj, (chip, chipTitle) in enumerate(zip(self.chip_numbers, self.chip_labels)):
                indivDataFilename   = indivDataFilenames[jjj]
                modelCoeffsFilename = modelCoeffsFilenames[jjj]
                outTableFilename    = outTableFilenames[jjj]
                if self.straight_line_fit:
                    straightLineFilename = straightLineFilenames[jjj]

                if (self.individualZP or (chip == 2)):
                    dxs   = [self.dxAll[jjj]]
                    dys   = [self.dyAll[jjj]]
                    rolls = [self.rollAll[jjj]]

                plateID   = self.plateIDAll[jjj]
                indices   = self.indicesAll[jjj]
                tObs      = self.tAll[jjj]
                rootnames = self.rootnamesAll[jjj]

                X_A = deepcopy(XAll_A[jjj])
                X_B = deepcopy(XAll_B[jjj])

                ## Initialize the reference coordinates
                xiRef  = deepcopy(self.xiAll[jjj])
                etaRef = deepcopy(self.etaAll[jjj])

                ## Initialize the raw coordinates
                xyRaw = self.xyRawAll[jjj]

                ## Initialize the weights using the match residuals
                ## weights = np.ones(X.shape[0])
                residuals = self.matchResAll[jjj]

                ## Use the weights to estimate the mean and covariance matrix of the residual
                ## distribution. Calculate the mean and covariance matrix for individual exposures,
                ## as they are time-dependent
                weights = np.zeros(residuals.shape[0])
                for i in range(self.nOkay):
                    j = self.okayIDs[i]

                    selection = plateID == j

                    nSelection = selection[selection].size

                    mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(residuals[selection], np.ones(nSelection))

                    weights[selection] = stat.wdecay(stat.getMahalanobisDistances(residuals[selection], mean,
                                                                                  np.linalg.inv(cov)))

                previousWeightSum = np.sum(weights)

                nIterTotal = 0

                plotFilename1 = "{0:s}/plot_time_dependent_model_chip{1:d}_pOrder{2:d}_kOrder{3:d}_nKnots{4:d}_residualDistribution.pdf".format(
                    outDir, chip, self.pOrder, self.kOrder, self.nKnots)

                plotFilename2 = "{0:s}/plot_time_dependent_model_chip{1:d}_pOrder{2:d}_kOrder{3:d}_nKnots{4:d}_residualsXY.pdf".format(
                    outDir, chip, self.pOrder, self.kOrder, self.nKnots)

                if makePlots:
                    pp1 = PdfPages(plotFilename1)

                    pp2 = PdfPages(plotFilename2)

                for iteration in range(N_ITER_OUTER):
                    print("OUTER_ITERATION {0:d}, AVERAGE SHIFTS AND ROLL:".format(iteration + 1),
                          np.nanmean(dxs[iteration]), np.nanmean(dys[iteration]), np.nanmean(rolls[iteration]))
                    if (self.individualZP or (chip == 2)):
                       xiRef, etaRef = self._shiftRotateReferenceCoordinates(xiRef, etaRef, plateID, dxs[iteration],
                                                                             dys[iteration], rolls[iteration])
                    else:
                        for (dx, dy, roll) in zip(dxs, dys, rolls):
                            xiRef, etaRef = self._shiftRotateReferenceCoordinates(xiRef, etaRef, plateID, dx, dy, roll)

                    for iteration2 in range(N_ITER_INNER):
                        nIterTotal += 1

                        nStars = xiRef.size

                        W = sparse.spdiags([weights], 0)

                        A_A = X_A.T @ W @ X_A
                        A_B = X_B.T @ W @ X_B

                        b_xi  = (X_A.T @ W @ (xiRef / self.scalerX)).reshape((-1, 1))
                        b_eta = (X_B.T @ W @ (etaRef / self.scalerY)).reshape((-1, 1))

                        coeffsA, res, rnk, s = linalg.lstsq(A_A.todense(), b_xi, overwrite_a=True, overwrite_b=True)

                        coeffsA = coeffsA.flatten() * self.scalerX / scalerArrayAll_A[jjj]

                        coeffsB, res, rnk, s = linalg.lstsq(A_B.todense(), b_eta, overwrite_a=True, overwrite_b=True)

                        coeffsB = coeffsB.flatten() * self.scalerY / scalerArrayAll_B[jjj]

                        if ((((iteration2 + 1) % 10) == 0) or (iteration2 == 0)) and saveIntermediateResults:
                            coeffsAFilename = "{0:s}/coeffsA_chip{1:d}_pOrder{2:d}_kOrder{3:d}_nKnots{4:d}_iter1_{5:03d}_iter2_{6:03d}.npy".format(
                                outDir, chip, self.pOrder, self.kOrder, self.nKnots, iteration + 1, iteration2 + 1)

                            np.save(coeffsAFilename, coeffsA)

                            coeffsBFilename = "{0:s}/coeffsB_chip{1:d}_pOrder{2:d}_kOrder{3:d}_nKnots{4:d}_iter1_{5:03d}_iter2_{6:03d}.npy".format(
                                outDir, chip, self.pOrder, self.kOrder, self.nKnots, iteration + 1, iteration2 + 1)

                            np.save(coeffsBFilename, coeffsB)

                        ## Residuals already in pixel and in image axis
                        residualsXi  = xiRef  - ((X_A.multiply(scalerArrayAll_A[jjj])) @ coeffsA)
                        residualsEta = etaRef - ((X_B.multiply(scalerArrayAll_B[jjj])) @ coeffsB)

                        rmsXi  = np.sqrt(np.average(residualsXi ** 2,  weights=weights))
                        rmsEta = np.sqrt(np.average(residualsEta ** 2, weights=weights))

                        residuals = np.vstack([residualsXi, residualsEta]).T

                        ## Use the weights to estimate the mean and covariance matrix of the residual
                        ## distribution
                        for i in range(self.nOkay):
                            j = self.okayIDs[i]

                            selection = plateID == j

                            mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(residuals[selection], weights[selection])

                            weights[selection] = stat.wdecay(stat.getMahalanobisDistances(residuals[selection],
                                                                                          mean, np.linalg.inv(cov)))

                        ## What we now call 'retained' are those stars with full weight
                        retained0 = weights >= 1.0

                        ## We have non-full weight stars but non-zero weights
                        nonFull = (~retained0) & (weights > 0)

                        ## Finally those stars with zero weights
                        rejected = weights <= 0

                        weightSum = np.sum(weights)

                        weightSumDiff = np.abs(weightSum - previousWeightSum) / weightSum

                        ## Assign the current weight summation for the next iteration
                        previousWeightSum = weightSum

                        if ((((iteration2 + 1) % 10) == 0) or (iteration2 == 0)):
                            elapsedTime = time.time() - startTime

                            print(chip, iteration + 1, iteration2 + 1,
                                  "N_STARS: {0:d}/{1:d}".format(xiRef[~rejected].size, (self.xiAll[jjj].size)),
                                  "RMS: {0:.6f} {1:.6f}".format(rmsXi, rmsEta), "W_SUM: {0:0.6f}".format(weightSum),
                                  "Elapsed time: {0}".format(convertTime(elapsedTime)))

                            if makePlots:
                                xSize = 4
                                ySize = xSize

                                fig = plt.figure(figsize=(xSize, ySize), rasterized=True)

                                ax = fig.add_subplot(111)

                                ax.plot(residuals[rejected][:, 0], residuals[rejected][:, 1], '.', markersize=markerSize,
                                        label=r'$w = 0$', color=discardedColor, rasterized=True)
                                ax.plot(residuals[nonFull][:, 0], residuals[nonFull][:, 1], '.', markersize=markerSize,
                                        label=r'$0 < w < 1$', color=nonFullColor, rasterized=True)
                                ax.plot(residuals[retained0][:, 0], residuals[retained0][:, 1], '.', markersize=markerSize,
                                        label=r'$w = 1$', color=retainedColor, rasterized=True)

                                ax.axhline()
                                ax.axvline()

                                xMin1, xMax1 = ax.get_xlim()
                                yMin1, yMax1 = ax.get_ylim()

                                maxRange = np.nanmax(np.abs(np.array([xMin1, xMax1, yMin1, yMax1])))

                                ax.set_xlim(-maxRange, +maxRange)
                                ax.set_ylim(-maxRange, +maxRange)

                                ax.set_aspect('equal')

                                ax.set_xlabel(r'$\Delta U$ [pix]')
                                ax.set_ylabel(r'$\Delta V$ [pix]')

                                ax.xaxis.set_major_locator(ticker.AutoLocator())
                                ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())

                                ax.yaxis.set_major_locator(ticker.AutoLocator())
                                ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

                                ax.legend(frameon=True)

                                ax.set_title(
                                    '{0:s}, $p$ = {1:d}\n$k$ = {2:d}, $n_k$ = {3:d}\niter1 {4:d}, iter2 {5:d}'.format(
                                        chipTitle, self.pOrder, self.kOrder, self.nKnots, iteration + 1, iteration2 + 1))

                                pp1.savefig(fig)

                                plt.close(fig=fig)

                                fig2, axes2 = plt.subplots(figsize=(xSize2, ySize2), nrows=nRows2, ncols=nCols2,
                                                           width_ratios=[2, 1], rasterized=True, sharex='col',
                                                           sharey='row')

                                xLabels = [r'$X_{\rm raw}$ [pix]', r'$Y_{\rm raw}$ [pix]']
                                yLabels = [r'$\Delta U$ [pix]', r'$\Delta V$ [pix]']

                                XY0 = np.array([self.X0, self.Y0[0]])

                                xMin = np.array([0, 0])
                                xMax = np.array([2.0 * self.scalerX, 2.0 * self.scalerY])

                                yMin = +np.inf
                                yMax = -np.inf

                                for axis1 in range(NAXIS):
                                    for axis2 in range(NAXIS):
                                        coordinatesDiscarded = xyRaw[rejected][:, axis2]
                                        residualsDiscarded = residuals[rejected][:, axis1]

                                        coordinatesNonFull = xyRaw[nonFull][:, axis2]
                                        residualsNonFull = residuals[nonFull][:, axis1]

                                        coordinatesRetained = xyRaw[retained0][:, axis2]
                                        residualsRetained = residuals[retained0][:, axis1]

                                        mean = np.nanmean(residuals[retained0][:, axis1])
                                        stdDev = np.nanstd(residuals[retained0][:, axis1])

                                        axes2[axis1, axis2].plot(coordinatesDiscarded, residualsDiscarded, '.',
                                                                 markersize=markerSize, zorder=1, label=r'$w = 0$',
                                                                 color=discardedColor, rasterized=True)
                                        axes2[axis1, axis2].plot(coordinatesNonFull, residualsNonFull, '.',
                                                                 markersize=markerSize, zorder=1, label=r'$0 < w < 1$',
                                                                 color=nonFullColor, rasterized=True)
                                        axes2[axis1, axis2].plot(coordinatesRetained, residualsRetained, '.',
                                                                 markersize=markerSize, zorder=1, label=r'$w = 1$',
                                                                 color=retainedColor, rasterized=True)

                                        axes2[axis1, axis2].axhline(0,
                                                                    color=plt.rcParams['axes.prop_cycle'].by_key()['color'][0],
                                                                    linestyle='--', zorder=2)

                                        axes2[axis1, axis2].axhline(mean, color='r', linestyle='-', zorder=3)

                                        ## xMin, xMax = axes2[axis1,axis2].get_xlim()

                                        resMin = mean - stdDev
                                        resMax = mean + stdDev

                                        yMin = np.nanmin(np.array([yMin, mean - 5.0 * stdDev, np.nanmin(residuals)]))
                                        yMax = np.nanmax(np.array([yMax, mean + 5.0 * stdDev, np.nanmax(residuals)]))

                                        axes2[axis1, axis2].fill_between([xMin[axis2], xMax[axis2]], [resMin, resMin],
                                                                         y2=[resMax, resMax], alpha=0.2, zorder=3)

                                        ## axes2[axis1, axis2].set_xlabel(xLabels[axis2])
                                        ## axes2[axis1, axis2].set_ylabel(yLabels[axis1])

                                        ## axes2[axis1, axis2].xaxis.set_major_locator(ticker.MultipleLocator(dX))
                                        ## axes2[axis1, axis2].xaxis.set_minor_locator(ticker.MultipleLocator(dMX))
                                        axes2[axis1, axis2].xaxis.set_major_locator(ticker.AutoLocator())
                                        axes2[axis1, axis2].xaxis.set_minor_locator(ticker.AutoMinorLocator())

                                        axes2[axis1, axis2].yaxis.set_major_locator(ticker.AutoLocator())
                                        axes2[axis1, axis2].yaxis.set_minor_locator(ticker.AutoMinorLocator())

                                        axes2[axis1, axis2].set_xlim(xMin[axis2], xMax[axis2])

                                ## print("Y_MIN:", yMin, "Y_MAX:", yMax)

                                yMaxMin = np.nanmax(np.abs(np.array([yMin, yMax])))

                                for axis1 in range(NAXIS):
                                    axes2[1, axis1].set_xlabel(xLabels[axis1])
                                    axes2[axis1, 0].set_ylabel(yLabels[axis1])
                                    for axis2 in range(NAXIS):
                                        axes2[axis1, axis2].set_ylim([-yMaxMin, +yMaxMin])

                                ## axes2[0,0].legend()

                                axCommons = plotting.drawCommonLabel('', '', fig2, xPad=0, yPad=0)

                                axCommons.set_title(
                                    '{0:s}, $p$ = {1:d}, $k$ = {2:d}, $n_k$ = {3:d}, iter1 {4:d}, iter2 {5:d}'.format(
                                        chipTitle, self.pOrder, self.kOrder, self.nKnots, iteration + 1,
                                        iteration2 + 1))

                                plt.subplots_adjust(wspace=0.0, hspace=0.0)

                                pp2.savefig(fig2, bbox_inches='tight', dpi=300)

                                plt.close(fig=fig2)

                        gc.set_threshold(2, 1, 1)

                        del residualsXi
                        del residualsEta
                        del residuals
                        gc.collect()

                        ## At the last iteration, re-calculate the shift and rolls
                        ## if ((iteration2+1) == (N_ITER_INNER)):
                        if ((weightSumDiff < 1.e-13) or (iteration2 + 1) == (N_ITER_INNER)):
                            ## Find the shift and rotation of the reference coordinates
                            ## using the new zero-th order coefficients and rotation angle
                            end_A1 = self.nImages * self.nParsIndiv_A[jjj]
                            end_B1 = self.nImages * self.nParsIndiv_B[jjj]

                            end_A2 = self.nImages * self.nParsIndiv_A[jjj] + N_PARS_TDD * self.nStraightLinePars_A[jjj]
                            end_B2 = self.nImages * self.nParsIndiv_B[jjj] + N_PARS_TDD * self.nStraightLinePars_B[jjj]

                            thisCoeffsA = np.zeros((self.n_chips, self.nImages), dtype=float)
                            thisCoeffsB = np.zeros_like(thisCoeffsA)
                            for ppp, thisP in enumerate([0, 2]):
                                if thisP in self.indivParsIndices_A[jjj]:
                                    ## print("Getting individual A{} coefficients...".format(thisP+1))
                                    iii = np.argwhere(self.indivParsIndices_A[jjj] == thisP).flatten()[0]
                                    ## print(thisP, iii)
                                    thisCoeffsA[ppp] = coeffsA[iii:end_A1:self.nParsIndiv_A[jjj]]
                                elif thisP in self.straightLinePars_A[jjj]:
                                    iii = np.argwhere(self.straightLinePars_A[jjj] == thisP).flatten()[0]
                                    start = end_A1 + iii * N_PARS_TDD
                                    thisCoeffsA[ppp] = coeffsA[start] + self.dtAll[jjj] * coeffsA[start+1]
                                elif thisP in self.splineParsIndices_A[jjj]:
                                    ## print("Getting A{} coefficients from time-dependent model...".format(thisP+1))
                                    iii = np.argwhere(self.splineParsIndices_A[jjj] == thisP).flatten()[0]
                                    ## print(thisP, iii)
                                    start = end_A2 + iii * self.nParsK
                                    end   = start + self.nParsK

                                    thisCoeffsA[ppp] = self.XtAll @ coeffsA[start:end]

                                if thisP in self.indivParsIndices_B[jjj]:
                                    ## print("Getting individual B{} coefficients...".format(thisP+1))
                                    iii = np.argwhere(self.indivParsIndices_B[jjj] == thisP).flatten()[0]
                                    ## print(thisP, iii)
                                    thisCoeffsB[ppp] = coeffsB[iii:end_B1:self.nParsIndiv_B[jjj]]
                                elif thisP in self.straightLinePars_B[jjj]:
                                    iii = np.argwhere(self.straightLinePars_B[jjj] == thisP).flatten()[0]
                                    start = end_B1 + iii * N_PARS_TDD
                                    thisCoeffsB[ppp] = coeffsB[start] + self.dtAll[jjj] * coeffsB[start+1]
                                elif thisP in self.splineParsIndices_B[jjj]:
                                    ## print("Getting B{} coefficients from time-dependent model...".format(thisP+1))
                                    iii = np.argwhere(self.splineParsIndices_B[jjj] == thisP).flatten()[0]
                                    ## print(thisP, iii)
                                    start = end_B2 + iii * self.nParsK
                                    end   = start + self.nParsK

                                    thisCoeffsB[ppp] = self.XtAll @ coeffsB[start:end]

                            dxs.append(thisCoeffsA[0])
                            dys.append(thisCoeffsB[0])
                            rolls.append(-np.arctan(thisCoeffsA[1] / thisCoeffsB[1]))

                            ## print("ROLL_ANGLES:")
                            ## print(rolls[iteration])

                            break
                        else:
                            X_A = X_A[~rejected]
                            X_B = X_B[~rejected]

                            weights = weights[~rejected]

                            xiRef = xiRef[~rejected]
                            etaRef = etaRef[~rejected]

                            xyRaw = xyRaw[~rejected]

                            plateID   = plateID[~rejected]
                            indices   = indices[~rejected]
                            tObs      = tObs[~rejected]
                            rootnames = rootnames[~rejected]

                    if (not (self.individualZP or (chip == 2))):
                        break

                if (self.individualZP or (chip == 2)):
                    self._writeLinearTransform(dxs, dys, rolls, plateID, chip, outDir)

                if makePlots:
                    pp1.close()

                    print("Residual 2d distribution plots saved to {0:s}".format(plotFilename1))

                    pp2.close()

                    print("Residual XY-distribution plots saved to {0:s}".format(plotFilename2))

                self._parseIndividualAndSplineCoefficientsDataFrame(jjj, chip, coeffsA, coeffsB,
                                                                   modelCoeffsFilename=modelCoeffsFilename,
                                                                   straightLineModelFilename=straightLineFilename,
                                                                   indivDataFilename=indivDataFilename)

                xiPred  = (X_A.multiply(scalerArrayAll_A[jjj])) @ coeffsA
                etaPred = (X_B.multiply(scalerArrayAll_B[jjj])) @ coeffsB

                residualsXi  = xiRef  - xiPred
                residualsEta = etaRef - etaPred

                outTable = QTable(
                    [xyRaw[:, 0], xyRaw[:, 1], xiPred, etaPred, xiRef, etaRef, residualsXi, residualsEta, weights, plateID,
                     indices, tObs, rootnames, np.full_like(rootnames, chip)], names=(
                    'X', 'Y', 'uPred', 'vPred', 'uRef', 'vRef', 'du', 'dv', 'weights', 'plateID', 'indices', 'tObs', 'rootname', 'chip'))

                outTable.write(outTableFilename, overwrite=True)

                print("Residual table written to {0:s}".format(outTableFilename))

        print("APPLYING TIME-DEPENDENT COEFFICIENTS TO SELECTED HST1PASS FILES...")
        fitResultsFilename = '{0:s}/fitResults_pOrder{1:d}_kOrder{2:d}.csv'.format(outDir, self.pOrder, self.kOrder)

        if (not os.path.exists(fitResultsFilename)):
            ## Read the output table from the time-dependent coefficient fitting
            resids = table.vstack([ascii.read(outTableFilename) for outTableFilename in outTableFilenames])

            ## Read individual SIP coefficients and spline coefficients
            df_indiv_data = pd.concat([pd.read_csv(indivDataFilename) for indivDataFilename in indivDataFilenames],
                                      ignore_index=True)
            df_spline_coeffs = pd.concat(
                [pd.read_csv(modelCoeffsFilename) for modelCoeffsFilename in modelCoeffsFilenames], ignore_index=True)

            df_straight_line_models = pd.concat(
                [pd.read_csv(straightLineFilename) for straightLineFilename in straightLineFilenames], ignore_index=True)

            self.data = self._getOutputDataFrame(self.pOrder)

            for i, (hst1passFile, imageFilename) in enumerate(zip(hst1passFiles, imageFilenames)):
                addendumFilename = hst1passFile.replace('.csv', '_addendum.csv')

                baseImageFilename = os.path.basename(hst1passFile).replace('_hst1pass_stand.csv', '')

                if (os.path.exists(imageFilename)) and (os.path.exists(addendumFilename)):
                    hduList = fits.open(imageFilename)

                    tstring = hduList[0].header['DATE-OBS'] + 'T' + hduList[0].header['TIME-OBS']
                    t_acs   = Time(tstring, scale='utc', format='fits')

                    if (self.tMin <= t_acs.decimalyear <= self.tMax):
                        print(i, hst1passFile)

                        rootname   = hduList[0].header['ROOTNAME']
                        filterName = hduList[0].header['FILTER1']
                        if ('clear' in filterName.lower()):
                            filterName = hduList[0].header['FILTER2']

                        dt = t_acs.tcb.decimalyear - self.tRef0.tcb.decimalyear

                        tExp = float(hduList[0].header['EXPTIME'])

                        pa_v3 = float(hduList[0].header['PA_V3'])

                        posTarg1 = float(hduList[0].header['POSTARG1'])
                        posTarg2 = float(hduList[0].header['POSTARG2'])

                        Xt = bspline.getForwardModelBSpline(t_acs.decimalyear, self.kOrder, self.tKnot)

                        ## We use the observation time, in combination with the proper motions to move
                        ## the coordinates into the time
                        self.refCat['xt'] = self.refCat['x'].values + self.refCat['pm_x'].values * dt
                        self.refCat['yt'] = self.refCat['y'].values + self.refCat['pm_y'].values * dt

                        hst1pass = table.hstack([ascii.read(hst1passFile, format='csv'),
                                                 ascii.read(addendumFilename, format='csv')])

                        ## Remove the xPred, yPred, xRef, and yRef columns
                        hst1pass.remove_columns(['xPred', 'yPred', 'xRef', 'yRef'])

                        ## Add new columns and assign default values
                        hst1pass['xCorr'] = np.nan  ## SIP-corrected coordinates in the xy detector frame
                        hst1pass['yCorr'] = np.nan
                        hst1pass['uPred'] = np.nan  ## SIP-corrected coordinates transformed into uv focal-plane frame
                        hst1pass['vPred'] = np.nan
                        hst1pass['uRef'] = np.nan  ## Reference sky coordinates (``true'') but transformed into the uv frame
                        hst1pass['vRef'] = np.nan
                        hst1pass['du'] = np.nan  ## Residuals between predicted and true uv-frame coordinates
                        hst1pass['dv'] = np.nan
                        hst1pass['retained'] = False
                        hst1pass['weights'] = 0.0  ## Final weights for all detected sources in the chip
                        hst1pass['xi'] = np.nan  ## Predicted sky coordinates in gnomonic projection (i.e. normal projection)
                        hst1pass['eta'] = np.nan
                        hst1pass['xiRef'] = np.nan  ## Reference sky coordinates (``true'') in gnomonic projection
                        hst1pass['etaRef'] = np.nan
                        hst1pass['resXi'] = np.nan  ## Residuals between predicted and true sky coordinates
                        hst1pass['resEta'] = np.nan
                        hst1pass['ra'] = np.nan  ## Predicted sky coordinates in equatorial frame
                        hst1pass['dec'] = np.nan
                        hst1pass['sourceID'] = np.zeros(len(hst1pass), dtype='<U24')

                        resids_selection = resids['plateID'] == i
                        resids_indices   = resids['indices'][resids_selection].value

                        if (resids_indices.size > 0):
                            ## This existing columns can be replaced with nans because we're going to use the
                            ## time-dependent model to calculate them, and we'll use the previously calculated
                            ## values
                            hst1pass['uRef'][resids_indices]     = resids['uRef'][resids_selection]
                            hst1pass['vRef'][resids_indices]     = resids['vRef'][resids_selection]
                            hst1pass['retained'][resids_indices] = True
                            hst1pass['weights'][resids_indices]  = resids['weights'][resids_selection]
                        else:
                            selection = hst1pass['refCatIndex'] >= 0

                            if (selection[selection].size > 0):
                                hst1pass['retained'][selection] = True

                                hst1pass['du'][selection] = hst1pass['uRef'][selection] - hst1pass['uPred'][selection]
                                hst1pass['dv'][selection] = hst1pass['vRef'][selection] - hst1pass['vPred'][selection]

                                ## calculate the initial values of the weights
                                residuals = np.vstack([hst1pass['du'][selection].value,
                                                       hst1pass['dv'][selection].value]).T

                                ## Use the weights to estimate the mean and covariance matrix of the residual distribution
                                mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(residuals,
                                                                                       np.ones(residuals.shape[0]))

                                ## Assign weights based on the standardized distance of the residuals from the mean
                                hst1pass['weights'][selection] = stat.wdecay(
                                    stat.getMahalanobisDistances(residuals, mean, np.linalg.inv(cov)))

                        corners      = []
                        cornerColors = []

                        for jjj, (chip, ver, chipTitle, chipColor) in enumerate(zip(self.chip_numbers,
                                                                                    self.header_numbers,
                                                                                    self.chip_labels,
                                                                                    self.chip_colors)):
                            startTime = time.time()

                            hdu = hduList['SCI', ver]

                            naxis1 = int(hdu.header['NAXIS1'])
                            naxis2 = int(hdu.header['NAXIS2'])

                            ## Zero point of the y coordinates.
                            if (ver == 1):
                                yzp = 0.0
                            else:
                                yzp += float(naxis2)

                            orientat = Angle(float(hdu.header['ORIENTAT']) * u.deg).wrap_at('360d').value
                            vaFactor = float(hdu.header['VAFACTOR'])

                            ## Now that we have the coefficients, we repeat the model building for ALL objects in the chip
                            selection = (hst1pass['k'] == chip)

                            hasRefStar = (hst1pass['refCatIndex'] >= 0)

                            refStarIdx = hst1pass[selection]['refCatIndex'].value

                            XC = hst1pass['X'][selection] - self.X0
                            YC = hst1pass['Y'][selection] - self.Y0[jjj]

                            XCorners = np.array([0.5, 0.5, naxis1 + 0.5, naxis1 + 0.5, 0.5])
                            YCorners = np.array([0.5, naxis2 + 0.5, naxis2 + 0.5, 0.5, 0.5])

                            if ((self.detectorName == 'WFC') and self.make_lithographic_and_filter_mask_corrections
                                    and self.own_d2imtable):
                                dcorr = np.array(litho.interp_dtab_ftab_data(self.dtabs[jjj],
                                                                             hst1pass['X'][selection].value,
                                                                             hst1pass['Y'][selection].value - yzp,
                                                                             self.XRef * 2, self.YRef * 2)).T

                                fcorr = np.array(litho.interp_dtab_ftab_data(self.ftabs[jjj],
                                                                             hst1pass['X'][selection].value,
                                                                             hst1pass['Y'][selection].value - yzp,
                                                                             self.XRef * 2, self.YRef * 2)).T

                                ## Apply the lithographic mask correction
                                XC -= (dcorr[:, 2] - fcorr[:, 2])
                                YC -= (dcorr[:, 3] - fcorr[:, 3])

                                ## Repeat for the corners
                                dcorr = np.array(litho.interp_dtab_ftab_data(self.dtabs[jjj], XCorners, YCorners,
                                                                             self.XRef * 2, self.YRef * 2)).T
                                fcorr = np.array(litho.interp_dtab_ftab_data(self.ftabs[jjj], XCorners, YCorners,
                                                                             self.XRef * 2, self.YRef * 2)).T

                                ## Apply the lithographic mask correction
                                XCorners -= (dcorr[:, 2] - fcorr[:, 2])
                                YCorners -= (dcorr[:, 3] - fcorr[:, 3])

                            if self.make_lithographic_and_filter_mask_corrections and (not self.own_d2imtable):
                                print("USING NON-SIP CORRECTIONS FROM THE FILE HEADER")
                                w = WCS(hdu, hduList)

                                XC, YC = w.det2im(np.array(hst1pass[['X', 'Y']][selection].to_pandas()) -
                                                  np.array([0, yzp]), 1).T
                                XC -= self.XRef
                                YC -= self.YRef

                                ## Repeat for the corners
                                XCorners, YCorners = w.det2im(np.vstack([XCorners, YCorners]).T, 1).T

                            ## Apply the zero points to the corner points
                            XCorners -= self.XRef
                            YCorners -= self.YRef

                            X, scalerArray = sip.buildModel(XC, YC, self.pOrder,
                                                            scalerX=self.scalerX, scalerY=self.scalerY)

                            XXCorners, _ = sip.buildModel(XCorners, YCorners, self.pOrder, scalerX=self.scalerX,
                                                          scalerY=self.scalerY)

                            thisCoeffsA = np.zeros((self.nParsSIP, 1), dtype=float)
                            thisCoeffsB = np.zeros_like(thisCoeffsA)

                            for p in self.indivParsIndices_A[jjj]:
                                thisCoeffsA[p, 0] = self._getIndividualCoeffs(rootname, p, 0, chip, df_indiv_data)

                            for p in self.indivParsIndices_B[jjj]:
                                thisCoeffsB[p, 0] = self._getIndividualCoeffs(rootname, p, 1, chip, df_indiv_data)

                            for p in self.straightLinePars_A[jjj]:
                                thisCoeffsA[p, 0] = self._getTDDCoeffs(p, 0, chip, df_straight_line_models,
                                                                       t_acs.utc.decimalyear)
                            for p in self.straightLinePars_B[jjj]:
                                thisCoeffsB[p, 0] = self._getTDDCoeffs(p, 1, chip, df_straight_line_models,
                                                                       t_acs.utc.decimalyear)

                            for p in self.splineParsIndices_A[jjj]:
                                thisCoeffsA[p, 0] = Xt @ self._getSplineCoeffs(p, 0, chip, df_spline_coeffs)

                            for p in self.splineParsIndices_B[jjj]:
                                thisCoeffsB[p, 0] = Xt @ self._getSplineCoeffs(p, 1, chip, df_spline_coeffs)

                            xPred = np.matmul(X * scalerArray, thisCoeffsA).flatten()
                            yPred = np.matmul(X * scalerArray, thisCoeffsB).flatten()

                            ## Extract the linear matrix that perform the affine transform from XY detector frame into V2-V3
                            ## focal plane frame.
                            CX, CY, R = sip.getCXCYCoeffsFromABCoeffs(thisCoeffsA.flatten(), thisCoeffsB.flatten())

                            hst1pass['uPred'][selection] = xPred
                            hst1pass['vPred'][selection] = yPred
                            hst1pass['du'][selection]    = hst1pass['uRef'][selection] - xPred
                            hst1pass['dv'][selection]    = hst1pass['vRef'][selection] - yPred

                            ## Now we calculate the SIP-corrected coordinates and store them in the table
                            hst1pass['xCorr'][selection] = ((X * scalerArray) @ CX).flatten()
                            hst1pass['yCorr'][selection] = ((X * scalerArray) @ CY).flatten()

                            ## Do the same for the corners
                            xCorners = ((XXCorners * scalerArray) @ CX).flatten()
                            yCorners = ((XXCorners * scalerArray) @ CY).flatten()

                            ra0Im = float(hdu.header['CRVAL1'])
                            dec0Im = float(hdu.header['CRVAL2'])

                            ## We calculate the CD Matrix used to transform the intermediate world coordinate
                            ## We take the reference coordinate to be the CRVAL1,2 in the header and a create a SkyCoord object
                            c0Im = SkyCoord(ra=ra0Im * u.deg, dec=dec0Im * u.deg, frame='icrs')

                            ## Select good quality stars
                            selection0 = (hst1pass['k'] == chip) & (hst1pass['q'] > 0) & (hst1pass['q'] <= self.qMax)

                            nStars0 = len(hst1pass['refCatIndex'][selection0].value)

                            selection  = selection0 & (hst1pass['refCatIndex'] >= 0) & hst1pass['retained']
                            refStarIdx = hst1pass['refCatIndex'][selection].value

                            nStars1 = refStarIdx.size

                            CDMatrix = np.full((2, 3), np.nan)

                            if (selection[selection].size > 10):
                                XCorr = hst1pass['xCorr'][selection].value
                                YCorr = hst1pass['yCorr'][selection].value

                                self.refCat = coords.getNormalCoordinatesInTable(self.refCat, 'xt', 'yt',
                                                                                 self.wcsRef, pqr0=self.pqr0)

                                ## The reference coordinates used for regression of the CD matrix is relative to
                                ## the current CRVAL1, CRVAL2 coordinates. No VAFACTOR corrections because we want the
                                ## CD matrix to transform coordinates into sky frame!
                                xiRef = (self.refCat.iloc[refStarIdx]['xi'].values * u.arcsec).to(u.deg)
                                etaRef = (self.refCat.iloc[refStarIdx]['eta'].values * u.arcsec).to(u.deg)

                                ## Store the reference coordinates back in pixel scale
                                hst1pass['xiRef'][selection] = xiRef.to_value(
                                    u.arcsec) / acsconstants.ACS_PLATESCALE.to_value(
                                    u.arcsec / u.pix)
                                hst1pass['etaRef'][selection] = etaRef.to_value(
                                    u.arcsec) / acsconstants.ACS_PLATESCALE.to_value(
                                    u.arcsec / u.pix)

                                ## Calculate the CD Matrix that transform the corrected coordinates
                                ## XCorr, YCorr into normal coordinates Xi, Eta
                                CDMatrix = astro.getCDMatrix(XCorr, YCorr, xiRef.value, etaRef.value,
                                                             weights=hst1pass['weights'][selection].value)

                                ## Replace the CRVAL1, CRVAL2 coordinates using the constants of the CD Matrix
                                c0Im = coords.getCelestialCoordinatesFromNormalCoordinates(CDMatrix[0, 0] * u.deg,
                                                                                           CDMatrix[1, 0] * u.deg,
                                                                                           self.c0, frame='icrs')

                                ## Apply the CD Matrix to all sources in the chip, in order to obtain the new normal coordinates
                                selectionChip = hst1pass['k'] == chip

                                H, _ = sip.buildModel(hst1pass['xCorr'][selectionChip].value,
                                                      hst1pass['yCorr'][selectionChip].value,
                                                      1)

                                ## Calculate the normal coordinates Xi, Eta and assign them to the table
                                hst1pass['xi'][selectionChip] = (
                                        ((H @ CDMatrix[0]) * u.deg) / acsconstants.ACS_PLATESCALE).to_value(u.pix)
                                hst1pass['eta'][selectionChip] = (
                                        ((H @ CDMatrix[1]) * u.deg) / acsconstants.ACS_PLATESCALE).to_value(u.pix)

                                ## Calculate the residuals
                                hst1pass['resXi'][selection] = (
                                        hst1pass['xi'][selection].value - hst1pass['xiRef'][selection].value)
                                hst1pass['resEta'][selection] = (
                                        hst1pass['eta'][selection].value - hst1pass['etaRef'][selection].value)

                                ## print("CD_ITERATION:", (iteration3 + 1))
                                ## print(CDMatrix)
                                ## print(hst1pass['resXi', 'resEta'][selection].to_pandas().describe())

                                ## Re-calculate the weights, in case it's not a plate used for
                                ## time-dependendent model calculation
                                if (resids_indices.size <= 0):
                                    residuals = np.vstack([hst1pass[selection]['resXi'].value,
                                                           hst1pass[selection]['resEta'].value]).T
                                    this_weights = np.ones(residuals.shape[0])

                                    ## Use the weights to estimate the mean and covariance matrix of the residual distribution
                                    mean, cov = stat.estimateMeanAndCovarianceMatrixRobust(residuals, this_weights)

                                    ## Assign weights based on the standardized distance of the residuals from the mean
                                    hst1pass[selection]['weights'] = stat.wdecay(stat.getMahalanobisDistances(residuals,
                                                                                                              mean,
                                                                                                              np.linalg.pinv(
                                                                                                                  cov)))

                                ## Build the transformation model for the corners
                                HCorners, _ = sip.buildModel(xCorners, yCorners, 1)

                                thisCorner = np.vstack([(((HCorners @ CDMatrix[0]) * u.deg) /
                                                         acsconstants.ACS_PLATESCALE).to_value(u.pix),
                                                        (((HCorners @ CDMatrix[1]) * u.deg) /
                                                         acsconstants.ACS_PLATESCALE).to_value(u.pix)])

                                ra0Im, dec0Im = c0Im.ra.value, c0Im.dec.value

                                corners.append(thisCorner)
                                cornerColors.append(chipColor)

                            ## Calculate the residuals (again)
                            hst1pass['resXi'][selection] = (
                                    hst1pass['xi'][selection].value - hst1pass['xiRef'][selection].value)
                            hst1pass['resEta'][selection] = (
                                    hst1pass['eta'][selection].value - hst1pass['etaRef'][selection].value)

                            ## Calculate the residuals on the sky plane
                            rmsXi  = np.nan
                            rmsEta = np.nan

                            residual_selection = (np.isfinite(hst1pass['resXi'][selection].value) &
                                                  np.isfinite(hst1pass['resEta'][selection].value) &
                                                  np.isfinite(hst1pass['weights'][selection].value))

                            if (np.sum(hst1pass['weights'][selection].value) > 0) and (residual_selection[residual_selection].size > 0):
                                rmsXi  = np.sqrt(stat.getWeightedAverage(hst1pass['resXi'][selection].value ** 2,
                                                                         hst1pass['weights'][selection].value))
                                rmsEta = np.sqrt(stat.getWeightedAverage(hst1pass['resEta'][selection].value ** 2,
                                                                         hst1pass['weights'][selection].value))

                            ## Do the same for residuals in the v2-v3 plane
                            rmsX = np.nan
                            rmsY = np.nan

                            residual_selection = (np.isfinite(hst1pass['du'][selection].value) &
                                                  np.isfinite(hst1pass['dv'][selection].value) &
                                                  np.isfinite(hst1pass['weights'][selection].value))

                            if (np.sum(hst1pass['weights'][selection].value) > 0) and (
                                    residual_selection[residual_selection].size > 0):
                                rmsX = np.sqrt(stat.getWeightedAverage(hst1pass['du'][selection].value ** 2,
                                                                       hst1pass['weights'][selection].value))
                                rmsY = np.sqrt(stat.getWeightedAverage(hst1pass['dv'][selection].value ** 2,
                                                                       hst1pass['weights'][selection].value))


                            self._writeData(rootname, filterName, chip, t_acs.tcb.decimalyear, pa_v3, orientat, vaFactor, tExp,
                                            posTarg1, posTarg2, 0, nStars0, nStars1, rmsX, rmsY, rmsXi, rmsEta,
                                            ra0Im, dec0Im, CDMatrix, thisCoeffsA.flatten(), thisCoeffsB.flatten(),
                                            CX.flatten(), CY.flatten(), R)

                            ## print("RESIDUALS FOR {0:s}".format(chipTitle))
                            ## print(hst1pass.to_pandas().loc[selection, ['resXi', 'resEta']].describe())

                            elapsedTime = time.time() - startTime
                            print("FITTING DONE FOR {0:s},".format(chipTitle), "elapsed time:", convertTime(elapsedTime),
                                  end='. ')

                        ## Assign name for each sources in each chip. We first grab the xi, eta from the catalogue.
                        xi = (hst1pass['xi'] * u.pix * acsconstants.ACS_PLATESCALE).to(u.arcsec)
                        eta = (hst1pass['eta'] * u.pix * acsconstants.ACS_PLATESCALE).to(u.arcsec)

                        argsel = np.argwhere(~np.isnan(hst1pass['xi']) & ~np.isnan(hst1pass['eta'])).flatten()

                        ## Calculate the equatorial coordinates and assign them to the table
                        c = coords.getCelestialCoordinatesFromNormalCoordinates(xi[argsel], eta[argsel], self.c0,
                                                                                frame='icrs')
                        hst1pass['ra'][argsel] = c.ra.value
                        hst1pass['dec'][argsel] = c.dec.value

                        ## Based on the equatorial coordinates assign a source ID for each source
                        hst1pass['sourceID'][argsel] = astro.generateSourceID(c)

                        ## Based on the equatorial coordinates assign a source ID for each source
                        ## hst1pass['sourceID'][argsel] = astro.generateSourceID(c)

                        ## Now we query the Gaia catalogue, if cross_match is set to True. For this we will have different
                        ## criteria than before. We now only cross-match sources with 0 < q <= Q_MAX, for these are more likely
                        ## to be bona-fide point-sources (i.e. stars).
                        if self.cross_match:
                            argsel = np.argwhere(~np.isnan(hst1pass['xi']) & ~np.isnan(hst1pass['eta']) &
                                                 (hst1pass['q'] > Q_MIN) & (hst1pass['q'] <= Q_MAX)).flatten()

                            c = SkyCoord(ra=hst1pass['ra'][argsel] * u.deg, dec=hst1pass['dec'][argsel] * u.deg,
                                         frame='icrs')

                            self.c_gdrx = self.c_gdrx.apply_space_motion(t_acs)

                            idx, sep, _ = c.match_to_catalog_sky(self.c_gdrx)

                            sep_pix = sep.to(u.mas) / acsconstants.ACS_PLATESCALE

                            selection_gdrx = sep_pix < MAX_SEP

                            ## We now assign a different source ID for sources with known GDR4 stars counterpart
                            hst1pass['sourceID'][argsel[selection_gdrx]] = self.gdrx_id[idx[selection_gdrx]]

                        ## Write the final table
                        outTableFilename = '{0:s}/{1:s}_hst1pass_stand_pOrder{2:d}_kOrder{3:d}_resids.csv'.format(
                            outDir, baseImageFilename, self.pOrder, self.kOrder)

                        hst1pass.write(outTableFilename, overwrite=True)

                        print("Final table written to", outTableFilename)

                        ## Plot the coordinates and their residuals on a common reference frame
                        if makePlots:
                            xSize3 = 12
                            ySize3 = 1.0075 * xSize3

                            xMin3, xMax3 = -5500, +5500
                            yMin3, yMax3 = xMin3, xMax3

                            dX3, dMX3 = 2000, 500
                            dY3, dMY3 = dX3, dMX3

                            resMin = -0.29
                            resMax = +0.29
                            dRes = 0.2
                            dMRes = 0.05

                            markerSize3 = 8

                            fig3, ax3 = plt.subplots(nrows=3, ncols=3, figsize=(xSize3, ySize3), sharex='col', sharey='row',
                                                     width_ratios=[1.0, 0.25, 0.25], height_ratios=[0.25, 0.25, 1.0])

                            ax3[0, 0].set_title(
                                hduList[0].header['ROOTNAME'] + ' --- ' + hduList[0].header['DATE-OBS'] + ' UT' +
                                hduList[0].header['TIME-OBS'] + ' --- ' +
                                '{0:0.1f} s'.format(float(hduList[0].header['EXPTIME'])))

                            ax3[0, 1].set_visible(False)
                            ax3[0, 2].set_visible(False)
                            ax3[1, 2].set_visible(False)

                            ## print("FINAL RESIDUALS (COMBINED):")
                            df_resids = hst1pass.to_pandas()

                            selection = (df_resids['refCatIndex'] >= 0) & df_resids['retained']

                            self.refCat = coords.getNormalCoordinatesInTable(self.refCat, 'xt', 'yt',
                                                                             self.wcsRef, pqr0=self.pqr0)

                            ## ...then we extract the values and convert them to pixels
                            xiRef = (self.refCat['xi'].values * u.arcsec) / acsconstants.ACS_PLATESCALE.to(
                                u.arcsec / u.pix)
                            etaRef = (self.refCat['eta'].values * u.arcsec) / acsconstants.ACS_PLATESCALE.to(
                                u.arcsec / u.pix)

                            ax3[2, 0].plot(xiRef, etaRef, '.', markersize=1, alpha=0.5, color='#fc8d62', zorder=0,
                                           rasterized=True)

                            sns.scatterplot(data=df_resids[selection], x='resXi', y='resEta', hue='weights', legend=False,
                                            ax=ax3[1, 1],
                                            s=markerSize3, rasterized=True)

                            sns.scatterplot(data=df_resids[selection], x='xi', y='resXi', hue='weights', legend=False,
                                            ax=ax3[0, 0],
                                            s=markerSize3, rasterized=True)
                            sns.scatterplot(data=df_resids[selection], x='xi', y='resEta', hue='weights', legend=False,
                                            ax=ax3[1, 0],
                                            s=markerSize3, rasterized=True)

                            sns.scatterplot(data=df_resids[selection], x='xi', y='eta', hue='weights', legend=True,
                                            ax=ax3[2, 0],
                                            s=markerSize3, rasterized=True)

                            sns.scatterplot(data=df_resids[selection], x='resXi', y='eta', hue='weights', legend=False,
                                            ax=ax3[2, 1],
                                            s=markerSize3, rasterized=True)
                            sns.scatterplot(data=df_resids[selection], x='resEta', y='eta', hue='weights', legend=False,
                                            ax=ax3[2, 2],
                                            s=markerSize3, rasterized=True)

                            for cornerIndex, (corner, cornerColor) in enumerate(zip(corners, cornerColors)):
                                ax3[2, 0].plot(corner[0], corner[1], '-', color=cornerColor)

                                if (cornerIndex == 0):
                                    originPixRef = corners[0][:, 0]
                                    xAxisPixRef  = corners[0][:, 3]
                                    yAxisPixRef  = corners[0][:, 1]

                                    xAxisPixRef = originPixRef + 1.2 * (xAxisPixRef - originPixRef)
                                    yAxisPixRef = originPixRef + self.yAxisExtendFactor * (yAxisPixRef - originPixRef)

                                    ax3[2, 0].annotate(r'$x$', color='k', xy=originPixRef, xycoords='data',
                                                       xytext=xAxisPixRef, textcoords='data', ha='center', va='center',
                                                       arrowprops=dict(arrowstyle="<-", color="k"), zorder=5)

                                    ax3[2, 0].annotate(r'$y$', color='k', xy=originPixRef, xycoords='data',
                                                       xytext=yAxisPixRef, textcoords='data', ha='center', va='center',
                                                       arrowprops=dict(arrowstyle="<-", color="k"), zorder=5)

                            resLabels = ['res_xi [pix]', 'res_eta [pix]']

                            for axis in range(NAXIS):
                                ax3[2, axis + 1].set_xlabel(resLabels[axis])
                                ax3[axis, 0].set_ylabel(resLabels[axis])

                                ax3[2, axis + 1].xaxis.set_major_locator(ticker.MultipleLocator(dRes))
                                ax3[2, axis + 1].xaxis.set_minor_locator(ticker.MultipleLocator(dMRes))

                                ax3[2, axis + 1].yaxis.set_major_locator(ticker.MultipleLocator(dY3))
                                ax3[2, axis + 1].yaxis.set_minor_locator(ticker.MultipleLocator(dMY3))

                                ax3[axis, 0].xaxis.set_major_locator(ticker.MultipleLocator(dX3))
                                ax3[axis, 0].xaxis.set_minor_locator(ticker.MultipleLocator(dMX3))

                                ax3[axis, 0].yaxis.set_major_locator(ticker.MultipleLocator(dRes))
                                ax3[axis, 0].yaxis.set_minor_locator(ticker.MultipleLocator(dMRes))

                                ax3[2, axis + 1].set_xlim(resMin, resMax)
                                ax3[axis, 0].set_ylim(resMin, resMax)

                                ax3[axis, 0].axhline(y=0, linewidth=1)
                                ax3[2, axis + 1].axvline(x=0, linewidth=1)

                            ax3[1, 1].xaxis.set_major_locator(ticker.MultipleLocator(dRes))
                            ax3[1, 1].xaxis.set_minor_locator(ticker.MultipleLocator(dMRes))
                            ax3[1, 1].yaxis.set_major_locator(ticker.MultipleLocator(dRes))
                            ax3[1, 1].yaxis.set_minor_locator(ticker.MultipleLocator(dMRes))

                            ax3[1, 1].axvline(x=0)
                            ax3[1, 1].axhline(y=0)

                            ax3[2, 0].axhline(linestyle='--', color='r', y=0, linewidth=1)
                            ax3[2, 0].axvline(linestyle='--', color='r', x=0, linewidth=1)

                            ax3[2, 0].set_xlabel(r'xi [pix]')
                            ax3[2, 0].set_ylabel(r'eta [pix]')

                            for iii in range(3):
                                ax3[iii, 0].xaxis.set_major_locator(ticker.MultipleLocator(dX3))
                                ax3[iii, 0].xaxis.set_minor_locator(ticker.MultipleLocator(dMX3))

                                ax3[2, iii].yaxis.set_major_locator(ticker.MultipleLocator(dY3))
                                ax3[2, iii].yaxis.set_minor_locator(ticker.MultipleLocator(dMY3))

                            ax3[2, 0].set_xlim(xMin3, xMax3)
                            ax3[2, 0].set_ylim(yMin3, yMax3)

                            ax3[2, 0].set_aspect('equal')

                            ax3[2, 0].invert_xaxis()

                            plt.subplots_adjust(wspace=0.0, hspace=0.0)

                            plotFilename3 = "{0:s}/plot_{1:s}_pOrder{2:d}_kOrder{3:d}_retainedSources_commonCoordinates.pdf".format(outDir,
                                                                                                                        baseImageFilename,
                                                                                                                        self.pOrder,
                                                                                                                        self.kOrder)

                            fig3.savefig(plotFilename3, dpi=300, bbox_inches='tight')

                            plt.close(fig=fig3)

                            print()

            pd.DataFrame(data=self.data).to_csv(fitResultsFilename, index=False, mode='w')

            print("Fit results written to", fitResultsFilename)

        elapsedTime = time.time() - startTimeAll
        print("ALL DONE! Elapsed time:", convertTime(elapsedTime))

    def _processFile(self, i, hst1passFile, imageFilename):
        addendumFilename = hst1passFile.replace('.csv', '_addendum.csv')

        baseImageFilename = os.path.basename(hst1passFile).replace('_hst1pass_stand.csv', '')

        rootname = baseImageFilename.split('_')[0]

        if (os.path.exists(imageFilename)) and (os.path.exists(addendumFilename)):
            hduList = fits.open(imageFilename)

            tstring = hduList[0].header['DATE-OBS'] + 'T' + hduList[0].header['TIME-OBS']
            t_acs = Time(tstring, scale='utc', format='fits')

            tExp = float(hduList[0].header['EXPTIME'])

            posTarg1 = float(hduList[0].header['POSTARG1'])
            posTarg2 = float(hduList[0].header['POSTARG2'])

            posTargResultant = np.sqrt(posTarg1 ** 2 + posTarg2 ** 2)

            if ((t_acs.decimalyear >= self.tMin) and (t_acs.decimalyear <= self.tMax) and (tExp > self.min_t_exp)
                    and (posTargResultant <= self.max_pos_targs)):
                pa_v3 = float(hduList[0].header['PA_V3'])

                dt = t_acs.tcb.decimalyear - self.tRef0.tcb.decimalyear

                ## We use the observation time, in combination with the proper motions to move
                ## the coordinates into the time
                self.refCat['xt'] = self.refCat['x'].values + self.refCat['pm_x'].values * dt
                self.refCat['yt'] = self.refCat['y'].values + self.refCat['pm_y'].values * dt

                hst1pass = table.hstack([ascii.read(hst1passFile, format='csv'),
                                         ascii.read(addendumFilename, format='csv')])

                delX = hst1pass['xPred'] - hst1pass['xRef']
                delY = hst1pass['yPred'] - hst1pass['yRef']

                matchRes = np.sqrt(delX ** 2 + delY ** 2)

                okays         = np.zeros(self.chip_numbers.size, dtype='bool')
                nGoodData     = np.zeros(self.chip_numbers.size, dtype=int)
                refStarRatios = np.zeros(self.chip_numbers.size, dtype=float)
                for jjj, chip in enumerate(self.chip_numbers):
                    selectionStar    = (hst1pass['k'] == chip) & (hst1pass['q'] > 0) & (hst1pass['q'] <= self.qMax)
                    selectionRefStar = (selectionStar & (hst1pass['refCatIndex'] >= 0) &
                                        (~np.isnan(hst1pass['nAppearances'])) &
                                        (hst1pass['nAppearances'] >= self.min_n_app) & (~np.isnan(matchRes)) &
                                        (matchRes <= self.max_pix_tol))

                    nStars         = len(hst1pass[selectionStar])
                    nGoodData[jjj] = len(hst1pass[selectionRefStar])

                    refStarRatios[jjj] = float(nGoodData[jjj]) / float(nStars)

                    if (nGoodData[jjj] > self.min_n_refstar) and (refStarRatios[jjj] > self.min_refstar_ratio):
                        okays[jjj] = True

                    '''
                    print(acsconstants.CHIP_LABEL(acsconstants.WFC[chip - 1], acsconstants.CHIP_POSITIONS[chip - 1]),
                          "N_STARS =", nGoodData[jjj], "OKAY:", okays[jjj])
                    ''';

                del selectionStar
                del selectionRefStar
                gc.collect()

                okayToProceed = np.prod(okays, dtype='bool')

                Xt = bspline.getForwardModelBSpline(t_acs.decimalyear, self.kOrder, self.tKnot)

                if okayToProceed:
                    print(rootname, end=' ')
                    self.selectedHST1PassFiles.append(hst1passFile)
                    self.selectedImageFiles.append(imageFilename)

                    self.nOkay += 1

                    self.okayIDs.append(i)

                    self.rootnames.append(rootname)
                    self.XtAll.append(Xt)
                    self.tObs.append(t_acs.decimalyear)

                    for jjj, (chip, ver) in enumerate(zip(self.chip_numbers, self.header_numbers)):
                        hdu = hduList['SCI', ver]

                        k = 1
                        if (self.detectorName == 'WFC'):
                            k = int(hdu.header['CCDCHIP'])

                        naxis1 = int(hdu.header['NAXIS1'])
                        naxis2 = int(hdu.header['NAXIS2'])

                        ## Zero point of the y coordinates.
                        if (ver == 1):
                            yzp = 0.0
                        else:
                            yzp += float(naxis2)

                        orientat = Angle(float(hdu.header['ORIENTAT']) * u.deg).wrap_at('360d').value
                        vaFactor = float(hdu.header['VAFACTOR'])

                        selection = (hst1pass['k'] == chip) & (hst1pass['refCatIndex'] >= 0) & (
                                hst1pass['q'] > 0) & (hst1pass['q'] <= self.qMax) & (
                                        ~np.isnan(hst1pass['nAppearances'])) & (
                                            hst1pass['nAppearances'] >= self.min_n_app) & (~np.isnan(matchRes)) & (
                                            matchRes <= self.max_pix_tol)

                        refStarIdx = hst1pass[selection]['refCatIndex'].value

                        nData = len(refStarIdx)

                        ## print("CHIP:", chipTitle, "N_STARS:", nData)

                        self.nDataAll[jjj] += nData

                        xi  = self.refCat.iloc[refStarIdx]['xt'].values / vaFactor
                        eta = self.refCat.iloc[refStarIdx]['yt'].values / vaFactor

                        XC = hst1pass['X'][selection] - self.X0
                        YC = hst1pass['Y'][selection] - self.Y0[jjj]

                        if ((self.detectorName == 'WFC') and self.make_lithographic_and_filter_mask_corrections
                                and self.own_d2imtable):
                            dcorr = np.array(litho.interp_dtab_ftab_data(self.dtabs[jjj],
                                                                         hst1pass['X'][selection].value,
                                                                         hst1pass['Y'][selection].value - yzp,
                                                                         self.XRef * 2, self.YRef * 2)).T

                            fcorr = np.array(litho.interp_dtab_ftab_data(self.ftabs[jjj],
                                                                         hst1pass['X'][selection].value,
                                                                         hst1pass['Y'][selection].value - yzp,
                                                                         self.XRef * 2, self.YRef * 2)).T

                            ## Apply the lithographic and filter mask correction
                            XC -= (dcorr[:, 2] - fcorr[:, 2])
                            YC -= (dcorr[:, 3] - fcorr[:, 3])

                            del dcorr
                            del fcorr

                        if self.make_lithographic_and_filter_mask_corrections and (not self.own_d2imtable):
                            ## print("USING NON-SIP CORRECTIONS FROM THE FILE HEADER")
                            w = WCS(hdu, hduList)

                            XC, YC = w.det2im(np.array(hst1pass[['X', 'Y']][selection].to_pandas()) -
                                              np.array([0, yzp]), 1).T
                            XC -= self.XRef
                            YC -= self.YRef

                        Xp, self.scalerArray = sip.buildModel(XC, YC, self.pOrder,
                                                              scalerX=self.scalerX,
                                                              scalerY=self.scalerY)


                        Xkp_A = np.zeros((Xp.shape[0], self.nParsK * self.nParsSpline_A[jjj]))
                        Xkp_B = np.zeros((Xp.shape[0], self.nParsK * self.nParsSpline_B[jjj]))

                        for ii, p in enumerate(self.splineParsIndices_A[jjj]):
                            for k in range(self.nParsK):
                                Xkp_A[:, ii * self.nParsK + k] = Xt[0, k] * Xp[:, p]

                        for ii, p in enumerate(self.splineParsIndices_B[jjj]):
                            for k in range(self.nParsK):
                                Xkp_B[:, ii * self.nParsK + k] = Xt[0, k] * Xp[:, p]

                        if (self.nStraightLinePars_A[jjj].size > 0):
                            Xtdd_A = np.zeros((Xp.shape[0], N_PARS_TDD * self.nStraightLinePars_A[jjj]))
                            for ii, p in enumerate(self.straightLinePars_A[jjj]):
                                Xtdd_A[:, ii * N_PARS_TDD] = Xp[:, p]
                                Xtdd_A[:, ii * N_PARS_TDD + 1] = Xp[:, p] * (t_acs.utc.decimalyear - self.tdd_date)
                            self.XtddAll_A[jjj].append(sparse.csr_matrix(Xtdd_A, dtype='d'))

                        if (self.nStraightLinePars_B[jjj].size > 0):
                            Xtdd_B = np.zeros((Xp.shape[0], N_PARS_TDD * self.nStraightLinePars_B[jjj]))
                            for ii, p in enumerate(self.straightLinePars_B[jjj]):
                                Xtdd_B[:, ii * N_PARS_TDD] = Xp[:, p]
                                Xtdd_B[:, ii * N_PARS_TDD + 1] = Xp[:, p] * (t_acs.utc.decimalyear - self.tdd_date)
                            self.XtddAll_B[jjj].append(sparse.csr_matrix(Xtdd_B, dtype='d'))

                        if (self.indivParsIndices_A[jjj].size > 0):
                            self.XpAll_A[jjj].append(Xp[:, self.indivParsIndices_A[jjj]])
                        if (self.indivParsIndices_B[jjj].size > 0):
                            self.XpAll_B[jjj].append(Xp[:, self.indivParsIndices_B[jjj]])

                        self.XkpAll_A[jjj].append(sparse.csr_matrix(Xkp_A, dtype='d'))
                        self.XkpAll_B[jjj].append(sparse.csr_matrix(Xkp_B, dtype='d'))

                        centerStar = np.argmin(np.sqrt(XC ** 2 + YC ** 2))

                        self.xiAll[jjj].append(xi)
                        self.etaAll[jjj].append(eta)

                        self.xyRawAll[jjj].append(
                            np.vstack([hst1pass['X'][selection], hst1pass['Y'][selection] - yzp]).T)

                        self.plateIDAll[jjj].append(np.full(nData, i, dtype=int))
                        self.indicesAll[jjj].append(np.argwhere(selection).flatten())

                        self.tAll[jjj].append(np.full(nData, t_acs.utc.decimalyear))
                        self.dtAll[jjj].append(np.full(nData, t_acs.utc.decimalyear - self.tdd_date))

                        self.rootnamesAll[jjj].append(np.full(nData, rootname, dtype=object))

                        ## Initialize the shift in x and y using the central sky coordinates of the image
                        ra0Im = float(hdu.header['CRVAL1'])
                        dec0Im = float(hdu.header['CRVAL2'])

                        xi0, eta0 = self.wcsRef.wcs_world2pix(np.array([ra0Im]), np.array([dec0Im]), 1)

                        self.dxAll[jjj].append(xi0[0])
                        self.dyAll[jjj].append(eta0[0])
                        self.rollAll[jjj].append(np.deg2rad(orientat))

                        self.matchResAll[jjj].append(np.array([delX[selection], delY[selection]]).T)

                        self.nDataImages[jjj].append(nData)

                hduList.close()

                gc.set_threshold(2, 1, 1)
                ## print('Thresholds:', gc.get_threshold())
                ## print('Counts:', gc.get_count())

                del hduList
                del hst1pass
                gc.collect()
                ## print('Counts:', gc.get_count())
            else:
                del hduList
                gc.collect()

    def _shiftRotateReferenceCoordinates(self, xiRef, etaRef, plateID, dx, dy, rotation):
        for i in range(self.nOkay):
            j = self.okayIDs[i]

            sx, sy, roll = dx[i], dy[i], rotation[i]

            selection = plateID == j

            xiRef[selection], etaRef[selection] = coords.shift_rotate_coords(xiRef[selection],
                                                                             etaRef[selection],
                                                                             sx, sy, roll)
        return xiRef, etaRef

    def _writeLinearTransform(self, dxsAll, dysAll, rotationsAll, plateID, chip, outDir):
        nIter = len(dxsAll)
        for i in range(self.nOkay):
            rootname = self.rootnames[i]

            dxs   = []
            dys   = []
            rolls = []

            for ii in range(nIter):
                dxs.append(dxsAll[ii][i])
                dys.append(dysAll[ii][i])
                rolls.append(rotationsAll[ii][i])

            df_linear = pd.DataFrame(data={'dx': dxs, 'dy': dys, 'rotation': rolls})

            linearTransformFilename = "{0:s}/linearTransform_{1:s}_chip{2:d}_pOrderIndiv{3:d}_pOrder{4:d}_kOrder{5:d}.csv".format(
                outDir, rootname, chip, self.pOrderIndiv, self.pOrder, self.kOrder)

            df_linear.to_csv(linearTransformFilename, index=True)

    def _getColumnNamesForIndividualCoefficients(self, jjj):
        columns_indiv = ['rootname', 'tObs', 'chip']

        for p in range(self.nParsSIP):
            if (p in self.indivParsIndices_A[jjj]):
                columns_indiv.append(r'{0:s}_{1:d}'.format(acsconstants.COEFF_LABELS[0], p + 1))
            if (p in self.indivParsIndices_B[jjj]):
                columns_indiv.append(r'{0:s}_{1:d}'.format(acsconstants.COEFF_LABELS[1], p + 1))
        return columns_indiv

    def _getColumnNamesForStraightLineModels(self):
        return ['p', 'coeff_label', 'chip', 'tdd_date', 'constant', 'slope']

    def _getColumnNamesForSplineCoefficients(self):
        columns_model = ['p', 'coeff_label', 'chip']

        for iii in range(self.nParsK):
            columns_model.append('k_{0:d}'.format(iii))

        return columns_model

    def _parseIndividualAndSplineCoefficientsDataFrame(self, jjj, chip, coeffsA, coeffsB,
                                                       modelCoeffsFilename='./splineCoeffs.csv',
                                                       straightLineModelFilename='./straightLineCoefficients.csv',
                                                       indivDataFilename='./individualCoeffs.csv'):
        data_indiv = [self.rootnames, self.tObs, np.full_like(self.tObs, chip, dtype=int)]
        data_straightLine = []
        data_model = []

        columns_indiv = self._getColumnNamesForIndividualCoefficients(jjj)
        columns_straight_line = self._getColumnNamesForStraightLineModels()
        columns_model = self._getColumnNamesForSplineCoefficients()

        for p in range(self.nParsSIP):
            for axis in range(acsconstants.NAXIS):
                coeffsIndiv = None
                coeffsStraightLineModel = None
                coeffsModel = None

                if ((p in self.indivParsIndices_A[jjj]) or (p in self.indivParsIndices_B[jjj])):
                    if (axis == 0) and (p in self.indivParsIndices_A[jjj]):
                        iii  = np.argwhere(self.indivParsIndices_A[jjj] == p).flatten()[0]
                        end  = self.nImages * self.nParsIndiv_A[jjj]
                        jump = self.nParsIndiv_A[jjj]

                        coeffsIndiv = coeffsA[iii:end:jump]

                    elif (axis == 1) and (p in self.indivParsIndices_B[jjj]):
                        iii  = np.argwhere(self.indivParsIndices_B[jjj] == p).flatten()[0]
                        end  = self.nImages * self.nParsIndiv_B[jjj]
                        jump = self.nParsIndiv_B[jjj]

                        coeffsIndiv = coeffsB[iii:end:jump]

                if ((p in self.straightLinePars_A[jjj]) or (p in self.straightLinePars_B[jjj])):
                    if (axis == 0) and (p in self.straightLinePars_A[jjj]):
                        iii   = np.argwhere(self.straightLinePars_A[jjj] == p).flatten()[0]
                        start = self.nImages * self.nParsIndiv_A[jjj]
                        end   = start + N_PARS_TDD

                        coeffsStraightLineModel = coeffsA[start:end]

                    elif (axis == 1) and (p in self.straightLinePars_B[jjj]):
                        iii   = np.argwhere(self.straightLinePars_B[jjj] == p).flatten()[0]
                        start = self.nImages * self.nParsIndiv_B[jjj]
                        end   = start + N_PARS_TDD

                        coeffsStraightLineModel = coeffsB[start:end]

                if ((p in self.splineParsIndices_A[jjj]) or (p in self.splineParsIndices_B[jjj])):
                    if (axis == 0) and (p in self.splineParsIndices_A[jjj]):
                        iii   = np.argwhere(self.splineParsIndices_A[jjj] == p).flatten()[0]
                        start = (self.nImages * self.nParsIndiv_A[jjj] + N_PARS_TDD * self.nStraightLinePars_A[jjj] +
                                 iii * self.nParsK)
                        end   = start + self.nParsK

                        coeffsModel = coeffsA[start:end]

                    elif (axis == 1) and (p in self.splineParsIndices_B[jjj]):
                        iii   = np.argwhere(self.splineParsIndices_B[jjj] == p).flatten()[0]
                        start = (self.nImages * self.nParsIndiv_B[jjj] + N_PARS_TDD * self.nStraightLinePars_B[jjj] +
                                 iii * self.nParsK)
                        end   = start + self.nParsK

                        coeffsModel = coeffsB[start:end]

                if (coeffsIndiv is not None):
                    data_indiv.append(coeffsIndiv)

                if (coeffsStraightLineModel is not None):
                    dataLine = [p, r'{0:s}_{1:d}'.format(acsconstants.COEFF_LABELS[axis], p + 1), chip, self.tdd_date]

                    for coefficient in coeffsStraightLineModel:
                        dataLine.append(coefficient)

                    data_straightLine.append(dataLine)

                if (coeffsModel is not None):
                    dataLine = [p, r'{0:s}_{1:d}'.format(acsconstants.COEFF_LABELS[axis], p + 1), chip]

                    for coefficient in coeffsModel:
                        dataLine.append(coefficient)

                    data_model.append(dataLine)

        df_spline_coeffs = pd.DataFrame(data_model, columns=columns_model)

        df_spline_coeffs.to_csv(modelCoeffsFilename, index=False)

        df_indiv_data = pd.DataFrame(np.vstack(data_indiv).T.tolist(), columns=columns_indiv).sort_values(
            ['rootname', 'chip'], ascending=[True, True], ignore_index=True).reset_index(drop=True)

        df_indiv_data.to_csv(indivDataFilename, index=False)

        if self.straight_line_fit:
            df_straight_line = pd.DataFrame(data_straightLine, columns=columns_straight_line)

            df_straight_line.to_csv(straightLineModelFilename, index=False)

    def _getIndividualCoeffs(self, rootname, p, axis, chip, df):
        sel = df['rootname'].str.contains(rootname) & (df['chip'] == chip)
        if (df[sel].size > 0):
            columnName = '{0:s}_{1:d}'.format(acsconstants.COEFF_LABELS[axis], p + 1)
            if columnName in df.columns:
                return df[sel]['{0:s}_{1:d}'.format(acsconstants.COEFF_LABELS[axis], p + 1)].values[0]
            else:
                return 0.0
        else:
            return 0.0

    def _getTDDCoeffs(self, p, axis, chip, df, t):
        sel = (df['coeff_label'] == '{0:s}_{1:d}'.format(acsconstants.COEFF_LABELS[axis], p + 1)) & (df['chip'] == chip)
        c, m, tdd_date = df.loc[sel, ['constant', 'slope', 'tdd_date']].values.T
        return c + m * (t - tdd_date)



    def _getSplineCoeffs(self, p, axis, chip, df):
        sel = (df['coeff_label'] == '{0:s}_{1:d}'.format(acsconstants.COEFF_LABELS[axis], p + 1)) & (df['chip'] == chip)
        return df[sel][['k_{0:d}'.format(k) for k in range(self.nParsK)]].values.reshape((-1,1))