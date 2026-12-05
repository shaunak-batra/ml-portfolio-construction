# 04. Data audit (run on the real files on Dec 2, 2026)

Everything here was measured on the original WRDS files, not assumed. The files are now stored, unchanged in content, as parquet in `data_final/` (originals in `../DATA_backup`). Numbers are exact unless marked. Use this file to know what the data contains and which cleaning rules step 01 must apply.

## The files
| Config key | Original file name (parquet copy in `data_final/` has the same name without the compression ending) | What it is | Size and coverage |
|---|---|---|---|
| sp500_membership | `knq92xvoezw2nik8.csv.gz` (identical `.csv` next to it, ignore it) | Daily S&P 500 membership. Columns: dlycaldt, permno, hdrcusip, permco, siccd, mbrstartdt, mbrenddt, indno (1000500). | 3,786,604 rows, 1,239 permnos, 1996-01-02 to 2025-12-31, 7,550 trading days |
| permno_list | `permno_list.txt` | The same 1,239 permnos, one per line (Windows line endings) | 1,239 |
| crsp_daily | `crsp_daily_sp500_1996_2025.gz` | Daily CRSP data for those permnos. Columns: PERMNO, HdrCUSIP, Ticker, PERMCO, DlyCalDt, DlyDelFlg, DlyPrc, DlyCap, DlyRet, DlyRetx, DlyVol, ShrOut, DisFacPr, DisFacShr | 5,823,915 rows, includes days before and after membership (2,037,053 non-member days) |
| crsp_monthly | `crsp_monthly_1996_2025.csv.gz.gz` | Monthly CRSP for ALL stocks, not just the S&P 500 | 2,858,636 rows, 28,878 permnos (278,039 rows for our 1,239) |
| crsp_delists | `crsp_delists.csv.gz.gz` | Delisting events (delret, delreasontype, delstatustype) | 18,196 rows, 588 for our permnos |
| crsp_security_info | `crsp_security_info.csv.gz.gz` | Share class, security type, primary exchange, SIC, issuer type over time | 191,048 rows, 10,933 for our permnos |
| compustat_q | `compustat_fundq_1994_2025.zip.zip` | Quarterly accounting data with report date rdq. Single CSV inside the zip, 420 MB uncompressed. | 1,503,920 rows, 106,870 for linked members |
| compustat_a | `compustat_funda_1994_2025.gz` | Annual accounting data (backup only) | 376,293 rows |
| ccm_link | `ccm_link.csv.gz.gz` | Compustat to CRSP link table (gvkey, LPERMNO, LINKDT, LINKENDDT, LINKTYPE, LINKPRIM) | 110,597 rows |
| ff_daily | `ff_factors_daily.gz` | Fama-French factors plus momentum: date, mktrf, smb, hml, rf, umd (decimals) | 7,550 days, no nulls |
| ff_monthly | `ff_factors_monthly.gz` | Same, monthly, column dateff | 360 months, no nulls |
| ibes_statsum | `ibes_statsum_fy1.gz` | I/B/E/S consensus EPS, fiscal year 1. Columns include TICKER, STATPERS, NUMEST, MEDEST, MEANEST, ACTUAL, ANNDATS_ACT | 1,442,324 rows, 2000-01 to 2025-12 |
| ibes_link | `ibes_crsp_link.gz` | I/B/E/S ticker to permno link with SCORE (1 best) | 37,662 rows, 1,235 of our 1,239 permnos |
| index_vw | `sp500_index_daily_vw.gz` | CRSP value-weighted S&P 500 universe index, total return | 7,550 days |
| index_ew | `sp500_index_daily_ew.gz` | CRSP equal-weighted S&P 500 universe index, total return | 7,550 days |
| index_composite | `sp500_index_daily_composite.gz` | S&P 500 composite, price return only (DlyTotRet is 100% empty) | 7,550 days |

The originals are gzip or zip CSV files (several names end in `.gz.gz` or `.zip.zip` but are compressed once). They were converted to parquet without cleaning. ID columns (gvkey, cusip, ticker) and the link dates LINKDT and LINKENDDT are kept as text, other dates are real dates, and empty cells are missing values. Use `src.common.read_raw(key, columns=[...])`.

Units: CRSP DlyCap is in thousands of dollars, ShrOut in thousands of shares, DlyVol in shares. DlyCap equals DlyPrc times ShrOut exactly. Fama-French values are decimals (0.005 is 0.5%).

## What is good
- Membership: 498 to 508 members per day, mean 501.5, rising from 500 to about 505 after 2014 (companies with two share classes). No duplicate (permno, date). No rows outside a stock's own membership start and end. Longest gap between dates is 7 days (after September 11, 2001).
- The permno list and the membership file contain exactly the same 1,239 permnos.
- Non-financial members (SIC not in 6000 to 6999): about 412.8 per day on average. Financial firms are 17.7% of member days. No missing SIC in the membership file.
- Validation of the universe and returns: the equal-weighted average of members' daily returns matches the CRSP equal-weighted index (correlation 1.0, 7,550 days, mean absolute difference 0.03 basis points, annual return 11.42% against 11.45%). A value-weighted average using lagged market cap matches the CRSP value-weighted index (correlation 1.0, both 10.4% a year). Weighting by same-day market cap does NOT match, because it tilts toward the day's winners. Always use lagged market cap.
- Missing values on member days are rare: 12 member-days have no price and 125 have no daily return, out of 3.79M.
- Fundamentals: 180,141 of 180,555 member month-ends link to a gvkey (99.8%). 99.98% of those have a reported quarter, and only 0.12% are staler than 270 days. With a fresh quarter, total assets are 100% filled, sales 99.9%, common equity 99.6%, cost of goods sold 99.6%, net income 99.9%, shares 99.9%.
- I/B/E/S: 99.6% to 100% of members have a link with SCORE 2 or better (checked in 2002, 2010, 2020).
- History: at the first signal date (Jan 2001), 98.6% of members have at least 252 prior trading days and 91.8% have at least 1,260 (5 years). In Jan 2016 the shares are 98.8% and 94.6%.
- Daily extremes among members: 95 member-days with absolute return above 50%, 1 above 100%, 260 with price below $1. Nothing looks corrupted.

## What must be handled in step 01 and later steps
1. Duplicates. The daily file has 489 exact duplicate (permno, date) pairs (1,006 rows involved, 263 permnos). The monthly file has 25,358 duplicate pairs. All duplicates are identical rows. Use `drop_duplicates`.
2. Delisting returns. For every delisted stock, the last daily DlyRet already equals the delisting return (correlation 1.000, exactly equal on 563 of 563 cases with a nonzero delret). Do NOT compound the delisting return on top. The Shumway minus 30% rule applies only where the delisting return is missing: 4 of 588 delisted stocks. The last daily row dates 1 to 7 days before the delisting date in the delist table.
3. Delisting facts: 588 of our permnos delist between 1996 and 2025. Reason codes (delreasontype): UNAV 521 (mostly mergers, final payment status FPAY: 520), BKPY 36 (bankruptcy), LP 10, FING 10, CORQ 4, MVOT 3, INSC 3, DELQ 1. Mean delisting return is minus 3.3%, 26 are worse than minus 50%.
4. Zero prices. On the last row of a delisted stock, DlyPrc is 0 in 88% of cases and DlyCap is empty. Treat a price of 0 as missing. No negative prices were found in this pull (bid/ask averages would show as negative, take the absolute value if they appear).
5. Prices are not split adjusted. Build return indexes from DlyRet (or DlyRetx for price-only) and use them for moving averages and momentum. ShrOut changes with splits, so volume over shares outstanding stays consistent only on the same date.
6. CCM link. LINKENDDT is the string "E" for a link that is still open. LINKDT can be a date string too. Convert "E" to a far future date. Use link types LC and LU only. 1,238 of 1,239 permnos have any link and 1,236 have an LC or LU link. Permnos with no LC or LU link: 11762, 16267, 17700. 32 permnos map to more than one gvkey over time and 42 gvkeys map to more than one permno. Use the link valid on each date and prefer LINKPRIM P or C.
7. Compustat quarterly report dates. 3.4% of quarters have no rdq. The gap from quarter end to rdq has a median of 27 days, but 95 quarters report before the quarter ends and 251 report more than 180 days late (maximum 770). Rule: report_date equals rdq if it falls 0 to 180 days after quarter end, otherwise quarter end plus 90 days. A quarter is usable the day after report_date. 16 duplicate (gvkey, datadate) rows exist: keep one.
8. Missing accounting items for non-financial firms: current assets 5.2% and current liabilities 5.0% (so accruals will be about 5% missing), debt in current liabilities 5.5%, depreciation 6.0%, deferred taxes 19.3% (do not use deferred taxes in book equity), shares 3.4%. Financial firms are excluded anyway (current assets are 82% missing for them).
9. Nasdaq volume. Nasdaq volume is double counted before about 2004 (dealer trades counted on both sides). In June 2000, 63 of 510 members were on Nasdaq. Halve Nasdaq volume before 2004 (exchange from `crsp_security_info`) before computing turnover.
10. Share classes. 505 permnos but 500 permcos on 2020-06-30: 5 companies have two share classes in the index. Keep each permno as its own row and say so in the report.
11. Beta needs history. A 60-month beta at Jan 2001 is only possible for 91.8% of members with the full window. Use a shorter minimum window (for example 24 to 36 months) and treat the rest as missing.
12. The composite index file has no total return. Use the value-weighted and equal-weighted index files for benchmarks.
13. Unneeded columns. `crsp_monthly` covers all CRSP stocks but daily data exists only for the 1,239 S&P 500 stocks. A 1,000-stock universe is therefore not possible with this pull. The monthly file is for checks only.

## Quick reproduction snippets
```python
from src.common import read_raw
m = read_raw("sp500_membership", usecols=["dlycaldt","permno","siccd"], parse_dates=["dlycaldt"])
d = read_raw("crsp_daily").drop_duplicates(["PERMNO","DlyCalDt"])
```
Always pass `columns=[...]` for the big tables (daily prices, monthly, Compustat quarterly). Save results as parquet in `build/interim/` so later steps are fast.
