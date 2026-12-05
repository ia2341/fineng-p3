"""
data_french.py  --  Kritzman, Myrgren & Page (2009) reproduction (15.456 DP_Numerical)
=======================================================================================
Reads Ken French daily portfolio return CSVs and produces monthly covariance matrices
for the large-n proxy universe.

PORTFOLIO MAPPING
-----------------
  n=10  → first 10 columns of the 49 Industry Portfolios (daily)
  n=25  → first 25 columns of the 49 Industry Portfolios (daily)
  n=50  → all 49 columns of the 49 Industry Portfolios (labelled "50"; strictly 49)
  n=99  → the 100 size × book-to-market Portfolios (10x10, daily) less "ME9 BM10",
          the one portfolio with missing returns in the recent window (the slide's point)
  n=100 → all 100 of them, complete trading days only: a HISTORICAL construction kept
          for comparison (it is what the slides used before 10 Nov 2026), not on the slide

DATA SOURCE AND DOWNLOAD
------------------------
Kenneth R. French Data Library, daily value-weighted returns, four files:
  49_Industry_Portfolios_daily_CSV.zip, 100_Portfolios_10x10_daily_CSV.zip,
  Portfolios_Formed_on_ME_Daily_CSV.zip, 25_Portfolios_5x5_Daily_CSV.zip
from  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/
The kit does not ship them.  _fetch_zip() looks for each file in the data folder
(data/ next to this file, or the folder named by the environment variable FRENCH_DATA_DIR)
and downloads it there on first use; `python data_french.py --download` downloads all four
at once.  Every file, downloaded or found, is checked against the SHA-256 of the file the
slides were computed from (_SHA256 below; those files end on 30 April 2026).  A file that
differs is opened and checked: a damaged one stops the run with a message saying to delete it
and run again; a readable one gets a warning that French revises past data, so your numbers
can differ slightly from the slides.  A download is checked the same way before it is saved.
For a test without the internet, FRENCH_DATA_URL replaces the download address (for example
a file:// folder).

ESTIMATION WINDOW
-----------------
The last 252 COMPLETE trading days (no missing value in the selected columns) on or
before END_DATE = 2026-04-30.  For every universe on the slides (49 industries, size
deciles, 5x5 and the 99 size × B/M portfolios) these are 30 Apr 2025 - 30 Apr 2026, the
paper's 1-year daily estimation (KMP (June 2008 manuscript), p.20: daily returns from
January 2005 through January 2006).  The historical n=100 construction keeps ME9 BM10, which
has missing values on 250 of the 502 trading days from 30 Apr 2024 to 30 Apr 2026, so its
252 complete days are spread over two years.  The end date is pinned so that a newer
download gives the same window; set END_DATE to a later date to use newer data (your
large-n numbers will then differ from the slide's).

COVARIANCE CONSTRUCTION
-----------------------
1. Compute the daily sample covariance S of decimal returns over the 252-day window.
2. Convert to monthly:  Sigma_monthly = Sigma_daily * 21
   (daily * 252 = annual; annual / 12 = monthly; so daily * 21 = monthly).
   This is consistent with the asset-class convention (annual / 12) since
   252 trading days / 12 months = 21 trading days / month.
3. Shrink toward the diagonal target F = diag(S) (zero covariances, sample variances):
       Sigma_shrunk = (1 - delta) * S + delta * F
   The intensity delta uses the closed-form coefficient of the OAS estimator of Chen,
   Wiesel, Eldar & Hero (2010).  That formula was derived for a different target (the
   scaled identity trace(S)/n * I), so here it is a convenient, OAS-inspired choice of
   delta, with no optimality claim for this target.  Shrinkage pulls the estimate toward a
   better-conditioned matrix; the script prints the condition numbers before and after
   (cond_raw, cond_shrunk) and delta, which is small here (from about 0.009 for the size
   deciles to 0.05 for the first ten industries).
   The implied expected returns (reverse optimization) are mu = gamma * Sigma * phi*.

DEPENDENCIES
------------
numpy, plus hashlib, urllib.request, zipfile, io from the standard library.
pandas is NOT used.

OUTPUT
------
french_case(n)  →  Case namedtuple:
    names    list[str]  of length n (portfolio labels)
    Sigma    (n,n) ndarray  monthly shrunk covariance matrix
    phi_star (n,)  ndarray  equal weights (1/n each), the target phi*
    tau      (n,)  ndarray  flat per-unit transaction cost (0.0045 = 45 bps each)
    cond     float   condition number of the SHRUNK monthly Sigma
    cond_raw float   condition number of the RAW (unshrunk) monthly Sigma
"""

import argparse
import hashlib
import http.client
import io
import os
import urllib.error
import urllib.request
import zipfile
import zlib
from collections import namedtuple

import numpy as np

# ---------------------------------------------------------------------------- #
#  Data folder, the pinned window, and the files behind the slides              #
# ---------------------------------------------------------------------------- #
_KIT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

END_DATE = 20260430      # last day of the 252-day estimation window (YYYYMMDD)
WINDOW   = 252           # trading days in the estimation window
DROP_99  = "ME9 BM10"    # the 10x10 portfolio left out of the n=99 universe

# SHA-256 of the files the slides were computed from (data end 30 April 2026)
_SHA256 = {
    "49_Industry_Portfolios_daily_CSV.zip":
        "4ecc6d673fe658b4971f164d827ba9538313a5ce888ca4522684e8512ca08b37",
    "100_Portfolios_10x10_daily_CSV.zip":
        "bdf3f8d9243b83955ff7c54ba57649d35e39139ec7150e4586f8590b03562843",
    "Portfolios_Formed_on_ME_Daily_CSV.zip":
        "f732b1d50597cc5f60975efc54ddcbe1af39028eeef4621dc1ba0714314a7ffb",
    "25_Portfolios_5x5_Daily_CSV.zip":
        "d4e02b33f4605d32f84f2b035c5a8f7e8f1f550835d330a47aa837cb44f274b0",
}

# ---------------------------------------------------------------------------- #
#  French library URLs                                                          #
# ---------------------------------------------------------------------------- #
_BASE    = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
_URL_49  = _BASE + "49_Industry_Portfolios_daily_CSV.zip"
_URL_100 = _BASE + "100_Portfolios_10x10_daily_CSV.zip"
_URL_ME  = _BASE + "Portfolios_Formed_on_ME_Daily_CSV.zip"
_URL_5x5 = _BASE + "25_Portfolios_5x5_Daily_CSV.zip"
_ALL_URLS = (_URL_49, _URL_100, _URL_ME, _URL_5x5)

# ---------------------------------------------------------------------------- #
#  Output container                                                             #
# ---------------------------------------------------------------------------- #
Case = namedtuple("Case", ["names", "Sigma", "phi_star", "tau", "cond", "cond_raw"])


# ---------------------------------------------------------------------------- #
#  Find or download a file, and check it against the slides' version            #
# ---------------------------------------------------------------------------- #
def data_dir() -> str:
    """The data folder: FRENCH_DATA_DIR if set, else data/ next to this file."""
    return os.environ.get("FRENCH_DATA_DIR") or _KIT_DATA_DIR


def _zip_problem(raw: bytes):
    """None if `raw` is a readable ZIP whose members all pass their CRC check; otherwise a short
    description of what is wrong."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            if not zf.namelist():
                return "the ZIP file is empty"
            bad = zf.testzip()                 # reads every member and checks its CRC-32
            if bad is not None:
                return f"member {bad} fails its CRC check"
    except zlib.error as exc:                 # a malformed compressed stream
        return f"zlib.error: {exc}"
    except (zipfile.BadZipFile, OSError, EOFError, ValueError, RuntimeError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _check(fname: str, raw: bytes, how: str) -> None:
    """Compare a readable file's SHA-256 with the slides' version; warn clearly on a mismatch
    (a revised file, not a damaged one: damaged files are rejected before this)."""
    want = _SHA256.get(fname)
    got = hashlib.sha256(raw).hexdigest()
    if want is None or got == want:
        if how == "downloaded":
            print(f"  {fname}: downloaded, {len(raw) / 1e6:.1f} MB; it is the file the slides used.")
        return
    print(f"  WARNING: {fname} ({how}) is a readable data file, but not the one the slides were\n"
          f"           computed from (SHA-256 {got[:16]}... instead of {want[:16]}...).  Ken French\n"
          f"           revises past returns from time to time, so your numbers can differ slightly\n"
          f"           from the slides.  The pinned window end (END_DATE = {END_DATE}) limits the\n"
          f"           difference but does not remove it.")


def _fetch_zip(url: str) -> bytes:
    """Return the raw ZIP bytes of `url`'s file.

    Looks in data_dir() first; downloads the file there if it is missing (from `url`, or
    from FRENCH_DATA_URL + file name when that variable is set).
      * A file found in the folder that is not the slides' version is opened and every member
        CRC-checked: a damaged file stops the run with a message naming it and saying to
        delete it and run again (it will then be downloaded afresh); a readable but different
        file gets the revision warning of _check.
      * A download is checked the same way BEFORE it is saved: a damaged or non-ZIP download
        raises RuntimeError and nothing is saved.  It is written to <name>.part and renamed to
        <name> only when complete; if writing fails, the .part file is removed.
    """
    fname = url.split("/")[-1]
    folder = data_dir()
    local = os.path.join(folder, fname)
    if os.path.exists(local):
        with open(local, "rb") as f:
            raw = f.read()
        if hashlib.sha256(raw).hexdigest() != _SHA256.get(fname):
            problem = _zip_problem(raw)
            if problem:
                raise RuntimeError(f"{local} is damaged ({problem}).  Delete that file and run again: "
                                   f"the script will then download {fname} afresh.")
        _check(fname, raw, "found in " + folder)
        return raw
    # -- download (only when the file is missing)
    src = os.environ.get("FRENCH_DATA_URL")
    src = (src.rstrip("/") + "/" + fname) if src else url
    print(f"  {fname} not found in {folder}; downloading it from {src} ...")
    os.makedirs(folder, exist_ok=True)
    req = urllib.request.Request(src, headers={"User-Agent": "15.456 replication kit (data_french.py)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", None)
            if status not in (None, 200):
                raise RuntimeError(f"HTTP {status} fetching {src}")
            raw = resp.read()
    except (OSError, http.client.HTTPException) as exc:   # URLError, timeouts, dropped connections
        reason = getattr(exc, "reason", None) or exc
        raise RuntimeError(f"Could not download {src}: {reason}. Check the internet "
                           f"connection, or put the file in {folder} by hand.") from exc
    if not zipfile.is_zipfile(io.BytesIO(raw)):
        raise RuntimeError(f"{src} did not return a ZIP file (got {len(raw):,} bytes; the page may "
                           f"have moved).  Nothing was saved.  Download {fname} in a browser from "
                           f"the Kenneth R. French Data Library and put it in {folder}.")
    problem = _zip_problem(raw)
    if problem:
        raise RuntimeError(f"The download of {fname} from {src} is damaged ({problem}).  Nothing "
                           f"was saved; run again to retry the download.")
    part = local + ".part"
    try:
        with open(part, "wb") as f:
            f.write(raw)
        os.replace(part, local)           # never leave a partial file under the real name
    except OSError as exc:
        try:
            if os.path.exists(part):
                os.remove(part)
        except OSError:
            pass
        raise RuntimeError(f"Could not save {fname} in {folder}: {exc}.  Nothing was saved; check "
                           f"that the folder can be written and that the disk is not full.") from exc
    _check(fname, raw, "downloaded")
    return raw


# ---------------------------------------------------------------------------- #
#  French CSV parser                                                            #
# ---------------------------------------------------------------------------- #
def _parse_french_csv(raw_zip: bytes, drop_nan: bool = True) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Parse a Ken French daily-portfolio ZIP.

    Returns
    -------
    names  : list[str]  portfolio column headers (len = ncols)
    dates  : (nrows,) int  YYYYMMDD
    data   : (nrows, ncols) float  returns in decimal (NaN for missing)

    PARSING NOTES
    -------------
    French CSVs contain multiple stacked tables separated by blank lines.
    The FIRST table is the "Average Value Weighted Returns -- Daily" block.
    The header row of that block is the first non-blank row after the title line;
    data rows start immediately after the header and run until the first blank
    line or a row whose first token is not an 8-digit integer (YYYYMMDD).
    Returns are in percent; we convert to decimals.  Missing values are -99.99
    and -999; these are replaced with NaN, and with drop_nan=True rows containing
    any NaN are dropped.
    """
    # -- unzip in-memory
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(csv_name) as f:
            lines = f.read().decode("latin-1").splitlines()

    # -- find first header row (the row just before the first 8-digit date row)
    header_line_idx = None
    first_data_idx  = None
    for i, line in enumerate(lines):
        tokens = [t.strip() for t in line.split(",")]
        first = tokens[0]
        if len(first) == 8 and first.isdigit():
            # this is the first data row; header is immediately above
            first_data_idx  = i
            header_line_idx = i - 1
            break

    if first_data_idx is None:
        raise ValueError("Could not find data block in French CSV (no 8-digit date found).")

    # -- parse column names from header
    raw_header = [t.strip() for t in lines[header_line_idx].split(",")]
    # first token of the header is empty (the date column placeholder)
    names = [h for h in raw_header if h]  # drop the leading empty token

    # -- parse data rows until blank / non-date row
    date_list = []
    rows      = []
    for line in lines[first_data_idx:]:
        if not line.strip():
            break  # blank line = end of this table block
        tokens = [t.strip() for t in line.split(",")]
        first  = tokens[0]
        if len(first) != 8 or not first.isdigit():
            break
        date_list.append(int(first))
        vals = []
        for t in tokens[1:]:
            if not t:
                vals.append(np.nan)
            else:
                try:
                    vals.append(float(t))
                except ValueError:
                    vals.append(np.nan)
        rows.append(vals[:len(names)])  # guard against trailing commas

    dates = np.array(date_list, dtype=np.int64)
    data  = np.array(rows,      dtype=float)

    # -- replace French missing-value codes with NaN
    data[np.abs(data + 99.99) < 0.001] = np.nan   # -99.99
    data[data <= -990.0]                = np.nan   # -999 and similar

    # -- convert percent to decimal
    data = data / 100.0

    # -- drop rows with any NaN over ALL parsed columns. Some files (the ME
    #    breakpoints file) carry a near-empty column ("<= 0") that would wipe out
    #    every row; callers needing only a SUBSET pass drop_nan=False and drop after
    #    selecting their columns.
    if drop_nan:
        valid = ~np.any(np.isnan(data), axis=1)
        dates = dates[valid]
        data  = data[valid]

    return names, dates, data


def _window(dates: np.ndarray, data: np.ndarray, end: int = None, n: int = WINDOW):
    """Rows dated on or before `end` (default END_DATE), then the last `n` of them.
    Returns (window_dates, window_data)."""
    end = END_DATE if end is None else end
    keep = dates <= end
    dates, data = dates[keep], data[keep]
    w = min(n, data.shape[0])
    return dates[-w:], data[-w:]


# ---------------------------------------------------------------------------- #
#  Diagonal shrinkage with an OAS-inspired coefficient                          #
# ---------------------------------------------------------------------------- #
def _diagonal_shrink(X: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Shrink the sample covariance of the rows of X toward its diagonal.

    The target F is the sample covariance with all off-diagonal elements zeroed
    (F_ij = S_ij if i==j, else 0 -- the "assume uncorrelated" matrix).  The intensity
    delta is the closed-form coefficient of the OAS estimator (Chen, Wiesel, Eldar &
    Hero 2010), which was derived for the scaled-identity target trace(S)/n * I; with
    this diagonal target it is a convenient choice, not an optimal one.

    Returns
    -------
    Sigma_shrunk  (n,n) shrunk covariance matrix
    delta         float  shrinkage intensity actually used
    cond_raw      float  condition number of the unshrunk S
    """
    T, n = X.shape
    # -- demeaned returns
    Xc  = X - X.mean(axis=0)
    # -- sample covariance (1/T denominator)
    S   = Xc.T @ Xc / T

    # -- target: diagonal of S
    F   = np.diag(np.diag(S))

    # -- OAS-style intensity (the formula of Chen et al. 2010, eq. 23)
    #    delta = (1-2/n) tr(S^2) + tr(S)^2
    #            -------------------------------
    #            (T+1-2/n)(tr(S^2) - tr(S)^2/n)
    trS  = np.trace(S)
    trS2 = np.trace(S @ S)
    num  = (1.0 - 2.0 / n) * trS2 + trS ** 2
    den  = (T + 1.0 - 2.0 / n) * (trS2 - trS ** 2 / n)
    if den < 1e-12:
        # degenerate: tr(S^2) = tr(S)^2/n holds when all eigenvalues of S are equal
        # (a spherical covariance) or when there is one asset; no shrinkage
        delta = 0.0
    else:
        delta = min(1.0, max(0.0, num / den))

    # -- shrink
    Sigma_shrunk = (1.0 - delta) * S + delta * F

    cond_raw = float(np.linalg.cond(S))
    return Sigma_shrunk, delta, cond_raw


def _case_from_returns(R, names, label, wdates):
    """Monthly shrunk covariance, equal-weight target and flat 45 bps cost for returns R."""
    # cond_raw from _diagonal_shrink is not used: the condition number of the daily matrix
    # equals that of the monthly one (scaling by a positive scalar does not change it).
    Sigma_shrunk, delta, _ = _diagonal_shrink(R)
    Sigma_monthly_raw    = (R - R.mean(axis=0)).T @ (R - R.mean(axis=0)) / R.shape[0] * 21.0
    Sigma_monthly_shrunk = Sigma_shrunk * 21.0
    cond_raw = float(np.linalg.cond(Sigma_monthly_raw))
    cond_shr = float(np.linalg.cond(Sigma_monthly_shrunk))
    m = len(names)
    print(f"  [{label}]  cols={m}  window={R.shape[0]}d ({wdates[0]}-{wdates[-1]})  "
          f"shrinkage delta={delta:.4f}  cond_raw={cond_raw:.2e}  cond_shrunk={cond_shr:.2e}")
    return Case(names=names, Sigma=Sigma_monthly_shrunk, phi_star=np.full(m, 1.0 / m),
                tau=np.full(m, 0.0045), cond=cond_shr, cond_raw=cond_raw)


# ---------------------------------------------------------------------------- #
#  Main public function                                                         #
# ---------------------------------------------------------------------------- #
def french_case(n: int) -> "Case":
    """Build a Case for  n in {10, 25, 50, 99}  (and the historical n=100) from Ken French
    portfolio data: the last 252 complete trading days on or before END_DATE, the daily
    sample covariance scaled to monthly (×21), shrunk toward its diagonal.

    Parameters
    ----------
    n : int
        10/25/50 → 49-Industry (49 cols for n=50); 99 → 10x10 less ME9 BM10;
        100 → all 100 10x10 portfolios, complete days only (historical; see above).

    NOTES ON DESIGN CHOICES
    -----------------------
    Equal-weight target: the paper's large-n universes are equally weighted portfolios of
    stocks drawn from the S&P 500 (the note to its Table 5; the stocks are listed in its
    Exhibit A1, p.20); the kit uses Ken French
    portfolios as the proxy universe, also equally weighted.  Reverse optimization
    (mu = gamma*Sigma*phi*) makes the equal-weight target the MV optimum by construction.
    The QUALITATIVE pattern (MvD cheapest, bands/calendar degrading with n) is what the
    large-n experiment demonstrates -- exact levels are not the goal.
    """
    if n not in (10, 25, 50, 99, 100):
        raise ValueError(f"n must be in {{10, 25, 50, 99, 100}}; got {n}")

    if n <= 50:
        # 49 industries: rows complete across all 49 columns, then the first n columns
        all_names, dates, data = _parse_french_csv(_fetch_zip(_URL_49))
        col_idx = list(range(min(n if n < 50 else 49, data.shape[1])))
        sel_names = [all_names[i] for i in col_idx]
        wdates, R = _window(dates, data[:, col_idx])
        return _case_from_returns(R, sel_names, f"french_case n={n:3d} 49_Industry", wdates)

    if n == 100:
        # HISTORICAL: all 100 portfolios, days complete across all of them (two calendar years)
        all_names, dates, data = _parse_french_csv(_fetch_zip(_URL_100))
        wdates, R = _window(dates, data[:, :100])
        return _case_from_returns(R, all_names[:100], "french_case n=100 10x10 HISTORICAL complete-case", wdates)

    # n == 99: the 10x10 portfolios less ME9 BM10, days complete across the 99
    all_names, dates, data = _parse_french_csv(_fetch_zip(_URL_100), drop_nan=False)
    col_idx = [i for i, nm in enumerate(all_names[:100]) if nm.strip() != DROP_99]
    if len(col_idx) != 99:
        raise ValueError(f"expected to drop exactly one column '{DROP_99}' from the 10x10 file")
    sel = data[:, col_idx]
    ok = ~np.any(np.isnan(sel), axis=1)
    wdates, R = _window(dates[ok], sel[ok])
    return _case_from_returns(R, [all_names[i] for i in col_idx], "french_case n= 99 10x10 less ME9 BM10", wdates)


# ---------------------------------------------------------------------------- #
#  Size-decile case (10 ME-sorted portfolios, small → large)                   #
# ---------------------------------------------------------------------------- #

# Canonical decile names as labelled by Ken French in the ME daily file.
# Matching is done case- and whitespace-insensitively for robustness.
_ME_DECILE_KEYS = ["lo10", "dec2", "dec3", "dec4", "dec5",
                   "dec6", "dec7", "dec8", "dec9", "hi10"]


def decile_case() -> "Case":
    """Build a Case for the 10 Ken French size-decile portfolios (ME-sorted), small → large,
    the same way as french_case (last 252 complete days on or before END_DATE, monthly,
    shrunk toward the diagonal).  The 10 decile columns are "Lo 10", "Dec 2", ... "Hi 10";
    grouping columns ("Lo 30", "Med 40", quintiles, ...) are excluded."""
    raw_zip = _fetch_zip(_URL_ME)

    # -- parse WITHOUT the global NaN-row drop: the ME file's "<= 0" column is mostly
    #    missing and would wipe out every row. Select the 10 deciles first, drop after.
    all_names, dates, data = _parse_french_csv(raw_zip, drop_nan=False)

    def _key(s: str) -> str:
        return s.replace(" ", "").lower()

    key_to_idx = {_key(nm): i for i, nm in enumerate(all_names)}
    col_idx = []
    for dk in _ME_DECILE_KEYS:
        if dk not in key_to_idx:
            raise ValueError(
                f"decile_case: could not find decile '{dk}' in ME file columns "
                f"{all_names}.  Check that the first block is value-weighted daily."
            )
        col_idx.append(key_to_idx[dk])

    sel_data = data[:, col_idx]
    ok = ~np.any(np.isnan(sel_data), axis=1)       # rows missing in the selected deciles
    wdates, R = _window(dates[ok], sel_data[ok])   # (252, 10) daily decimal returns
    return _case_from_returns(R, [all_names[i] for i in col_idx], "decile_case", wdates)


# ---------------------------------------------------------------------------- #
#  Command line: download the files, or run the self-test                       #
# ---------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ken French data for the Kritzman examples")
    ap.add_argument("--download", action="store_true",
                    help="download any missing file into the data folder and check all four")
    args = ap.parse_args()
    if args.download:
        print(f"data folder: {data_dir()}")
        try:
            for u in _ALL_URLS:
                _fetch_zip(u)
        except RuntimeError as exc:
            raise SystemExit(f"stopped: {exc}")
        print("done.")
    else:
        print("=" * 70)
        print("data_french.py -- self-test")
        print("=" * 70)
        for n in (10, 25, 50, 99, 100):
            print(f"\n--- n = {n} ---")
            c = french_case(n)
            print(f"  names[:3]  : {c.names[:3]}")
            print(f"  names[-3:] : {c.names[-3:]}")
            print(f"  Sigma shape: {c.Sigma.shape}")
            assert np.allclose(c.Sigma, c.Sigma.T, atol=1e-12), "Sigma not symmetric!"
            min_eig = np.linalg.eigvalsh(c.Sigma).min()
            assert min_eig > 0, f"Sigma NOT positive-definite for n={n}: min eigenvalue = {min_eig:.3e}"
            print(f"  min eigenvalue: {min_eig:.3e}  (positive -> SPD OK)")
        print("\nAll assertions passed.")
