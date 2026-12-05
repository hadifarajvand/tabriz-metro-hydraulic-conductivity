# Proof-of-concept for classical cokriging with gstat.
# This script is intentionally not executed in the current environment because
# Rscript is not available here.
#
# Expected workflow:
# 1. Read verified Tabriz boreholes from data/raw/tabriz_21_boreholes.csv
# 2. Convert to a spatial object
# 3. Build primary variogram for k_cm_s or log10(k_cm_s)
# 4. Build secondary variogram for elevation_m
# 5. Fit cross-variogram with gstat
# 6. Run strict LOOCV
# 7. Compare RMSE and CE against ordinary kriging / regression kriging
#
# Example skeleton:
# library(sp)
# library(gstat)
# tabriz <- read.csv("data/raw/tabriz_21_boreholes.csv")
# tabriz$log_k <- log10(tabriz$k_cm_s)
# coordinates(tabriz) <- ~ easting + northing
# v_log <- variogram(log_k ~ 1, tabriz)
# v_elev <- variogram(elevation_m ~ 1, tabriz)
# # cross-variogram and cokriging setup would go here
#
# The repository currently documents this route only; it does not claim a
# completed classical cokriging run.
