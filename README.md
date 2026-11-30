# Florida Census Tract Frequent Mental Distress & Socioeconomic Analysis
## Overview and Purpose
This repository contains the Python analysis script and cleaned datasets used to examine neighborhood-level socioeconomic factors and spatial clustering of frequent mental distress (FMD) across Florida census tracts. Frequent mental distress is defined from CDC PLACES data as adults reporting fourteen or more days of poor mental health during the past thirty days, and tracts at or above the seventy-fifth percentile of crude frequent mental distress prevalence are labeled as high frequent mental distress. 

The analysis evaluates neighborhood socioeconomic predictors including poverty rate, housing cost burden, unemployment rate, high school education attainment percentage, and median age. It checks multicollinearity using Variance Inflation Factors, fits an eighty-twenty train-test logistic regression model, reports odds ratios, accuracy, precision, recall, F1-score, ROC-AUC, and a confusion matrix plot, and evaluates spatial clustering of crude mental distress prevalence across neighboring census tracts using Global Moran's I with row-standardized Queen contiguity spatial weights. 

## Submission
This repository is submitted as a final project containing the analysis script and cleaned datasets.

# Scripts 
The main script in this repository is "fl_mental_distress_analysis.py", which has a function to calculate Variance Inflation Factors, a function to load and format the ACS CSV files, and a main section that runs the full analysis and spatial check. 

The "calculate_vif" function calculates the Variance Inflation Factor for the selected predictor columns using "statsmodels.stats.outliers_influence.variance_inflation_factor" so multicollinearity can be checked before running the regression model.

The "load_acs_csv" function reads an unzipped American Community Survey data CSV file as strings, removes the descriptive label row where "GEO_ID" equals "Geography", builds an eleven-digit "TractFIPS" identifier from the last eleven characters of "GEO_ID", and converts requested columns to numeric values while turning non-numeric or suppressed entries into missing values. 

The "main" function loads the Florida mental distress CSV ("places_fl_clean.csv"), the five 2024 ACS five-year data CSV files, and the 2026 TIGER/Line Florida census tract shapefile ("tl_2026_12_tract.shp"). It standardizes tract identifiers, computes housing cost burden by summing "DP04_0141PE" and "DP04_0142PE", renames median age ("S0101_C01_032E"), poverty rate (S1701_C03_001E"), unemployment rate ("S2301_C04_001E"), and high school education percentage (S1501_C02_014E"), merges the tables on "TractFIPS", and drops rows with missing or suppressed values. It then defines the seventy-fifth percentile binary target, checks VIF values, splits the data eighty-twenty with "random_state=67", trains a logistic regression model ("solver='lbfgs'", "max_iter=1000"), prints odds ratios, accuracy, precision, recall, F1-score, support, and ROC-AUC, displays the confusion matrix plot, and joins the cleaned tract data to the shapefile on eleven-digit tract IDs to compute Global Moran's I ("mi.I" and "mi.p_sim") using Queen contiguity weights. It also plots and saves "fl_fmd_map.png", a map of high frequent mental distress across Florida census tracts.

## Datasets
This repository includes "places_fl_clean.csv", which is a cleaned Florida census tract subset containing "TractFIPS" and "MHLTH_CrudePrev" prepared from the CDC PLACES 2025 census tract dataset so the file fits within GitHub size limits.

It also includes the five 2024 ACS five-year data CSV files ("ACSDP5Y2024.DP04-Data.csv", "ACSST5Y2024.S0101-Data.csv", "ACSST5Y2024.S1701-Data.csv", "ACSST5Y2024.S2301-Data.csv", and "ACSST5Y2024.S1501-Data.csv") along with the 2026 TIGER/Line Florida census tract shapefile ("tl_2026_12_tract.shp") and its associated files such as ".shx", ".dbf", ".prj", and ".cpg".

## Required packages
Before running the script, install the required Python packages ("numpy", "pandas", "matplotlib", "scikit-learn", "statsmodels", "geopandas", "libpysal", and "esda") using "pip install numpy pandas matplotlib scikit-learn statsmodels geopandas libpysal esda".

Keep "fl_mental_distress_analysis.py", all required CSV files, and all "tl_2026_12_tract.*" shapefile files in the same working directory, then run "python fl_mental_distress_analysis.py" from the terminal or IDE. The script prints the CSV columns, VIF table, odds ratios table, model accuracy, precision, recall, F1-score, support, ROC-AUC score, Global Moran's I value, and simulated p-value, and opens a window showing the confusion matrix plot. 

## Basic troubleshooting
If you encounter a "FileNotFoundError", check that "places_fl_clean.csv", all five ACS data CSV files, and all "tl_2026_12_tract.*" files are located in the same folder from which you are running Python and match the filenames in "main()".

If you see a "KeyError" on a dataset column, make sure you are pointing to the "*-Data.csv" files rather than metadata or notes files, and note that the script supports "places_fl_clean.csv" whether or not "StateAbbr" is present. If "Missing features:" is printed and logistic regression is skipped, verify that all five predictor columns merged cleanly onto the dataset. 

If "libpysal" prints a warning that the weights matrix is not fully connected with two disconnected components, that reflects non-contiguous or island census tracts in Florida that do not share a boundary or vertex with adjacent mainland tracts under Queen contiguity; Moran's I still calculates, though spatial neighbor definitions on disconnected tracts are a limitation to note.

Finally, close the Matplotlib confusion matrix window if script execution pauses there so the spatial analysis output finishes printing, and if "geopandas" or "libpysal" has trouble installing on Windows, update "pip" or install inside a clean virtual environment.

## License
This repository uses the MIT License; see the "LICENSE" file in the repository for full terms.





