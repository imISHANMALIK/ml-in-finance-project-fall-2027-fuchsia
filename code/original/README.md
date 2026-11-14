# FUCHSIA
## ML In Finance Project

##  Overview
This project provides a Python-based **inference harness** for producing probability-of-default predictions from raw financial statement data. It performs:

1. **Ratio Construction**
2. **Winsorization using precomputed bounds**
3. **Median imputation**
4. **LOWESS Transformation using stored metadata**
5. **Prediction using a pre-trained GAM model**
6. **Calibration to final PD values**

The system consists of:
- `harness.py` → Coordinates the full scoring pipeline. Loads data, runs preprocessing, applies the estimator, and generates PD predictions. 
- `predictor.py` →  Generates and exports model predictions. Computes PD values for each firm and saves the output in a clean CSV format.
- `estimator.py` →  Training code for Lowess transformation, Calibration and probability computation. 
- `preprocessor.py` → Cleans and transforms raw financial statements into model-ready ratios. Includes feature selection, winsorization and hierarchical median imputation.

---

##  Project Structure
```
project/
│
├── harness.py                  
├── estimator.py     
├── predictor.py  
├── preprocessor.py   
├── meta_data_for_lowess_final.pkl      
├── median_imputer_by_legal_struct_ateco_sector.pkl      
├── full_gam_model.pkl  
├── requirements.txt     
├── calibration_metadata.pkl         
└── README.md 
```
Install the requirements using:
```
pip install -r requirements.txt
```
To execute the harness:
```
python3 harness.py --input_csv <input_name> --output_csv <output_name>
```
Include the input file in <input_name> and desired output file name in <output_name>


# Fuchsia — PD Model for Banca Massiccia Description

This Project is a **one-year Probability of Default (PD)** modeling pipeline built for *Banca Massiccia*, a large Italian bank, to improve underwriting decisions and reduce losses from bad loans. 

The project focuses on (1) **careful target alignment** to avoid look-ahead bias, (2) **finance-aware preprocessing** (accounting-identity reconstruction, ratio construction, robust imputation, winsorization, LOWESS-based transforms), and (3) an interpretable final model (**Logistic GAM**) with **calibration** to real-world base rates.

---

## Problem statement

Banca Massiccia wants better predictions of a prospective borrower’s **one-year PD** using machine learning to support underwriting optimization.

---

## Key modeling assumptions & target definition

We assume default outcomes are known only up to **2013-05-31**, and financial statements with a **Dec 31** statement date become available by **May 31 of the next year** (a 5-month reporting lag). 

To prevent look-ahead bias, we discard statement-date rows that cannot be mapped to a valid prediction window (e.g., 2012-12-31) and exclude post-default financial statements because they can be distorted and not representative for underwriting. 

The unit of analysis is **firm-year**. A default flag is constructed so each default event is matched to the financial statement that would have been available to predict it.


## Data & feature engineering

### 1) Accounting-identity reconstruction
Missing values are reconstructed using **financial accounting identities**, validated on rows where all required variables are present. 

### 2) Ratio construction
Ratios are built across liquidity, leverage, coverage, profitability, and selected level indicators. 

### 3) Ratio imputation (sector × legal-structure medians)
We impute **ratios** (not raw levels) to reduce error amplification, using medians grouped by **ATECO sector** and **legal structure**. 

Imputation is performed in a **walk-forward** manner: medians used for a training year come only from prior years (with a documented exception for the earliest year). 

### 4) Winsorization
Outliers (reporting mistakes, exceptional events, exploding ratios due to small denominators) are handled via winsorization; thresholds are selected by inspecting distribution stability across tail-trimming levels. 

### 5) Feature selection & multicollinearity control
We start with univariate AUC screening, then use VIF/correlation analysis to remove redundant predictors while preserving useful signal. 

### 6) Quantile mapping + LOWESS smoothing
Each variable is mapped to observed default rates across quantile buckets, then smoothed using **LOWESS** to capture stable, non-parametric relationships.

---

## Modeling

We compare **Logistic Regression**, **Decision Tree**, and **Logistic GAM**, first with a train-through-2010/test-on-2011 setup, then using a walk-forward evaluation. Logistic GAM performs best across walk-forward iterations. 

We also bootstrap AUC to assess variance; with similar standard deviations across candidates, Logistic GAM achieves the best mean AUC and is chosen as the final model. 

---

## Calibration

Calibration is done in two steps:

1. **Binning + LOWESS smoothing:** train on 2007–2010, score 2011, bin by predicted PD, then smooth the empirical curve.  
2. **Bayesian base-rate adjustment:** align model outputs to a “world probability” default rate of **2.8%** (motivated by Banca d’Italia reporting).

---

## Deployment design

The final Logistic GAM plus the full preprocessing stack is wrapped into a **single preprocessing + scoring pipeline**. For new firm-year financial statements, the system:

1. reconstructs variables and creates ratios,  
2. imputes missing ratios using historical medians,  
3. applies winsorization and LOWESS transforms using stored metadata,  
4. outputs a calibrated one-year PD. 

---

## When NOT to use this model

This model is not intended for:
- non-Italian firms,
- firms with total assets below **€1.5MM**,
- firms outside non-finance / insurance exclusions,
- firms with post-default “fresh-start” accounting dynamics (excluded from training).

---

## Ethics, governance, and risk controls

The pipeline is designed to avoid protected attributes or proxies (fair lending), support interpretability, and encourage human-in-the-loop credit decisions. The deployment should follow privacy/regulatory requirements (e.g., GDPR) and include monitoring, backtesting, periodic recalibration, and drift detection. 

---


## Team

- **Rishabh Patil**   
- **Siddhanta Paudel** 
- **Srijan Sthapit** 

---

## Pitch Deck
📎 **Fuchsia Pitch Deck (PDF):** [View here](Fuchsia_Pitch_Deck.pdf)

