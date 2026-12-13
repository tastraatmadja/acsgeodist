from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy import wcs
from matplotlib import path as mpltPath
import numpy as np

'''
Given a SkyCoord coordinate, return the normal triad pqr
at the coordinate. First row = p, second row = q, third
row = r
'''
def getNormalTriad(c):
    sinRA = np.sin(c.ra)
    cosRA = np.cos(c.ra)
    sinDE = np.sin(c.dec)
    cosDE = np.cos(c.dec)

    return np.array([[-sinRA, cosRA, 0.0],
                     [-sinDE * cosRA, -sinDE * sinRA, cosDE],
                     [+cosDE * cosRA, cosDE * sinRA, sinDE]])

def getCelestialCoordinatesOfNormalTriad(pqr):
    c = SkyCoord(x=pqr[2,0], y=pqr[2,1], z=pqr[2,2], representation_type='cartesian', frame='icrs').spherical
    c.ra, c.dec = c.lon, c.lat
    return c

'''
Given a SkyCoord coordinate, return the r vector at the
point.
'''
def getRTriad(c):
    sinRA = np.sin(c.ra)
    cosRA = np.cos(c.ra)
    sinDE = np.sin(c.dec)
    cosDE = np.cos(c.dec)

    return np.vstack([+cosDE * cosRA, cosDE * sinRA, sinDE]).transpose()


'''
Given a SkyCoord object and a normal triad pqr0 around a 
reference point, return the normal coordinates
'''
def getNormalCoordinates(c, pqr0):
    r = getRTriad(c)
    r0DotR = np.sum(pqr0[2] * r, axis=1)

    ## Normal coordinates in arcsec
    xi = ((np.sum(pqr0[0] * r, axis=1) / r0DotR) * u.radian).to(u.arcsec)
    eta = ((np.sum(pqr0[1] * r, axis=1) / r0DotR) * u.radian).to(u.arcsec)

    del r
    del r0DotR

    return xi, eta

def getNormalCoordinatesInTable(tab, x, y, w, pqr0=None, selection=None):
    if selection is None:
        selection = np.full(len(tab), True, dtype=bool)

    tab['ra'] = np.nan
    tab['dec'] = np.nan
    tab['xi'] = np.nan
    tab['eta'] = np.nan

    tab.loc[selection, 'ra'], tab.loc[selection, 'dec'] = w.wcs_pix2world(tab.loc[selection, x].values,
                                                                          tab.loc[selection, y].values, 1)

    if pqr0 is None:
        c0 = SkyCoord(ra=w.wcs.crval[0] * u.deg,
                      dec=w.wcs.crval[1] * u.deg, frame='icrs')
        pqr0 = getNormalTriad(c0)

    xi, eta = getNormalCoordinates(
        SkyCoord(ra=tab.loc[selection, 'ra'].values * u.deg, dec=tab.loc[selection, 'dec'].values * u.deg,
                 frame='icrs'), pqr0)

    tab.loc[selection, 'xi']  = xi.to_value(u.arcsec)
    tab.loc[selection, 'eta'] = eta.to_value(u.arcsec)

    return tab

'''
From normal coordinates (xi, eta), calculate its observed
celestial coordinates r = {alpha, delta}. The celestial
coordinate (alpha0, delta0) of the center of the plate must be
known. The calculation assumes gnomonic projection.
@param xi
@param eta
@param c0 the reference coordinate in the form a SkyCoord object
@return Celestial coordinates (alpha, delta) in the form of SkyCoord object
'''
def getCelestialCoordinatesFromNormalCoordinates(xi, eta, c0, frame='icrs'):
    sinDelta0 = np.sin(c0.dec)
    cosDelta0 = np.cos(c0.dec)

    alpha = c0.ra + np.arctan2(xi.to_value(u.radian) / cosDelta0, 1.0 - eta.to_value(u.radian) * np.tan(c0.dec))
    delta = np.arcsin((sinDelta0 + eta.to_value(u.radian) * cosDelta0) / np.sqrt(
        1.0 + (xi.to_value(u.radian)) ** 2 + (eta.to_value(u.radian)) ** 2)).to(u.deg)

    return SkyCoord(ra=alpha, dec=delta, frame=frame)

def shift_rotate_coords(x, y, sx, sy, theta):
    return shift_rotate_scale_coords(x, y, sx, sy, 1.0, 1.0, theta)

'''
Rotate the coordinates clockwise theta and scale by px and py
'''
def shift_rotate_scale_coords(x, y, sx, sy, px, py, theta):
    dx = x - sx
    dy = y - sy
    xn =  dx * px * np.cos(theta) + dy * px * np.sin(theta)
    yn = -dx * py * np.sin(theta) + dy * py * np.cos(theta)
    return xn, yn

'''
Given 4 points of a rectangle vertices, calculate the middle point of the rectangle
'''
def getRectangleMidpoint(coords):
    midpoint1 = 0.5 * (coords + np.roll(coords, -1, axis=0))
    midpoint2 = 0.5 * (midpoint1 + np.roll(midpoint1, -2, axis=0))
    return midpoint2[0]

def calculateFootprintAndIfPointsAreInside(wcsIn, wcsOut, points=None, undistort=True, center=True):
    naxis1, naxis2 = wcsIn.pixel_shape

    if center:
        corners = np.array([[1, 1], [1, naxis2], [naxis1, naxis2], [naxis1, 1]], dtype=np.float64)
    else:
        corners = np.array([[0.5, 0.5], [0.5, naxis2 + 0.5], [naxis1 + 0.5, naxis2 + 0.5], [naxis1 + 0.5, 0.5]],
                           dtype=np.float64)

    corners -= 1 ## Subtract by one because pixel to pixel calculation has origin = 0

    corners_out = np.array(wcs.utils.pixel_to_pixel(wcsIn, wcsOut, corners[:,0], corners[:,1])).T

    if points is not None:
        path = mpltPath.Path(corners_out)
        in_footprint = path.contains_points(points)
    else:
        in_footprint = None

    return np.vstack([corners_out, corners_out[0]]), in_footprint

def getV2V3FromHeader(x, y, header, hduList, corrected=False):
    ## Use the WCS to correct the pixel coordinates for distortion
    if ((not corrected) and (hduList is not None)):
        w = wcs.WCS(header, fobj=hduList)

        xCorr, yCorr = w.pix2foc(x, y, 1)
    else:
        xCorr, yCorr = x, y

    ## Grab the reference x-y coordinates from the header
    xRef = float(header['IDCXREF'])
    yRef = float(header['IDCYREF'])

    ## Grab the reference v2-v3 coordinates from the header
    v2_0 = float(header['IDCV2REF'])
    v3_0 = float(header['IDCV3REF'])

    ## Grab the components of the matrix that transforms
    ## the image coordinates into v2-v3 coordinates
    ocx10 = float(header['OCX10'])
    ocx11 = float(header['OCX11'])
    ocy10 = float(header['OCY10'])
    ocy11 = float(header['OCY11'])

    dx = (xCorr - xRef)
    dy = (yCorr - yRef)

    detectorName = hduList[0].header['DETECTOR']
    if (detectorName == 'HRC'):
        return (v2_0 - ocx11 * dx - ocx10 * dy) * u.arcsec, (v3_0 + ocy11 * dx + ocy10 * dy) * u.arcsec
    elif (detectorName == 'SBC'):
        return (v2_0 + ocx11 * dx + ocx10 * dy) * u.arcsec, (v3_0 + ocy11 * dx + ocy10 * dy) * u.arcsec
    elif (detectorName == 'WFC'):
        return (v2_0 + ocx11 * dx + ocx10 * dy) * u.arcsec, (v3_0 - ocy11 * dx - ocy10 * dy) * u.arcsec
