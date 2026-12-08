r"""Physionet Challenge 2019.

## Physionet Challenge 2019 Data Set

The Challenge data repository contains one file per subject (e.g. training/p00101.psv for the
training data). The complete training database (42 MB) consists of two parts: training set A
(20,336 subjects) and B (20,000 subjects).

Each training data file provides a table with measurements over time. Each column of the table
provides a sequence of measurements over time (e.g., heart rate over several hours), where the
header of the column describes the measurement. Each row of the table provides a collection of
measurements at the same time (e.g., heart rate and oxygen level at the same time).

The table is formatted in the following way:

| HR  | O2Sat | Temp | ... | HospAdmTime | ICULOS | SepsisLabel |
|-----|-------|------|-----|-------------|--------|-------------|
| NaN | NaN   | NaN  | ... | -50         | 1      | 0           |
| 86  | 98    | NaN  | ... | -50         | 2      | 0           |
| 75  | NaN   | NaN  | ... | -50         | 3      | 1           |
| 99  | 100   | 35.5 | ... | -50         | 4      | 1           |

There are 40 predictor columns, including vital signs, laboratory values, and demographics.
The final column, SepsisLabel, flags sepsis beginning six hours before the defined onset,
where 1 indicates sepsis and 0 indicates no sepsis. Entries of NaN (not a number) indicate that
there was no recorded measurement of a variable at the time interval.

### More details

Data used in the competition is sourced from ICU patients in three separate hospital systems.
Data from two hospital systems will be publicly available; however, one data set will be censored
and used for scoring. The data for each patient will be contained within a single pipe-delimited
text file. Each file will have the same header, and each row will represent a single hour's worth
of data. Available patient co-variates consist of Demographics, Vital Signs, and Laboratory values,
which are defined in the tables below.

The following time points are defined for each patient:

- $tₛ$: clinical suspicion of infection, identified as the earlier of IV
  antibiotics and blood cultures. Cultures must follow antibiotics within 24 hours,
  or antibiotics must follow cultures within 72 hours. Antibiotics must be
  administered for at least 72 consecutive hours.
- $tₒ$: end organ damage, identified by a two-point deterioration in SOFA score
  within a 24-hour period.
- $tₑ$: sepsis onset, defined as $\min(tₛ, tₒ)$ when $tₛ − 24 ≤ tₒ ≤ tₛ + 12$,
  with times measured in hours. Otherwise, the patient is not marked as having sepsis.

### Columns in each training file

Vital signs occupy columns 1–8, laboratory values columns 9–34, demographics
columns 35–40, and the outcome column 41.

| Field            | Description                                                    |
|------------------|----------------------------------------------------------------|
| HR               | Heart rate (beats per minute)                                  |
| O2Sat            | Pulse oximetry (%)                                             |
| Temp             | Temperature (Deg C)                                            |
| SBP              | Systolic BP (mm Hg)                                            |
| MAP              | Mean arterial pressure (mm Hg)                                 |
| DBP              | Diastolic BP (mm Hg)                                           |
| Resp             | Respiration rate (breaths per minute)                          |
| EtCO2            | End tidal carbon dioxide (mm Hg)                               |
| BaseExcess       | Measure of excess bicarbonate (mmol/L)                         |
| HCO3             | Bicarbonate (mmol/L)                                           |
| FiO2             | Fraction of inspired oxygen (%)                                |
| pH               | N/A                                                            |
| PaCO2            | Partial pressure of carbon dioxide from arterial blood (mm Hg) |
| SaO2             | Oxygen saturation from arterial blood (%)                      |
| AST              | Aspartate transaminase (IU/L)                                  |
| BUN              | Blood urea nitrogen (mg/dL)                                    |
| Alkalinephos     | Alkaline phosphatase (IU/L)                                    |
| Calcium          | (mg/dL)                                                        |
| Chloride         | (mmol/L)                                                       |
| Creatinine       | (mg/dL)                                                        |
| Bilirubin_direct | Bilirubin direct (mg/dL)                                       |
| Glucose          | Serum glucose (mg/dL)                                          |
| Lactate          | Lactic acid (mg/dL)                                            |
| Magnesium        | (mmol/dL)                                                      |
| Phosphate        | (mg/dL)                                                        |
| Potassium        | (mmol/L)                                                       |
| Bilirubin_total  | Total bilirubin (mg/dL)                                        |
| TroponinI        | Troponin I (ng/mL)                                             |
| Hct              | Hematocrit (%)                                                 |
| Hgb              | Hemoglobin (g/dL)                                              |
| PTT              | partial thromboplastin time (seconds)                          |
| WBC              | Leukocyte count (count*10³/µL)                                 |
| Fibrinogen       | (mg/dL)                                                        |
| Platelets        | (count*10³/µL)                                                 |
| Age              | Years (100 for patients 90 or above)                           |
| Gender           | Female (0) or Male (1)                                         |
| Unit1            | Administrative identifier for ICU unit (MICU)                  |
| Unit2            | Administrative identifier for ICU unit (SICU)                  |
| HospAdmTime      | Hours between hospital admit and ICU admit                     |
| ICULOS           | ICU length-of-stay (hours since ICU admit)                     |
| SepsisLabel      | 1 from six hours before sepsis onset; 0 otherwise.             |
"""

__all__ = [
    # Constants
    "RAWDATA_SCHEMA",
    "STATIC_COVARIATES_METADATA",
    "STATIC_COVARIATES_METADATA_SCHEMA",
    "STATIC_COVARIATES_SCHEMA",
    "TIMESERIES_METADATA",
    "TIMESERIES_METADATA_SCHEMA",
    "TIMESERIES_SCHEMA",
    # Classes
    "PhysioNet2019",
]

import re
from pathlib import Path
from typing import Literal
from zipfile import ZipFile

import polars as pl
from tqdm.auto import tqdm

import tsdm.backend as B
from tsdm.datasets.base import PolarsDataset
from tsdm.hashing import hash_zip_contents
from tsdm.utils import remote
from tsdm.validation import ErrorHandler, validate_csv_header, validate_hash

TIMESERIES_METADATA = [
    ("patient",          None, None, None, None, None,      "Patient identifier"                         ),
    ("time",             None, None, None, None, "hours",   "ICU length of stay"                         ),
    ("HR",               0,    None, True, True, "bpm",     "Heart rate"                                 ),
    ("O2Sat",            0,    100,  True, True, "%",       "Pulse oximetry"                             ),
    ("Temp",             0,    None, True, True, "℃",       "Temperature"                                ),
    ("SBP",              0,    None, True, True, "mm Hg",   "Systolic BP"                                ),
    ("MAP",              0,    None, True, True, "mm Hg",   "Mean arterial pressure"                     ),
    ("DBP",              0,    None, True, True, "mm Hg",   "Diastolic BP"                               ),
    ("Resp",             0,    None, True, True, "bpm",     "Respiration rate"                           ),
    ("EtCO2",            0,    None, True, True, "mm Hg",   "End tidal carbon dioxide"                   ),
    # Laboratory values (columns 9-34)
    ("BaseExcess",       None, None, True, True, "mmol/L",  "Measure of excess bicarbonate"              ),
    ("HCO3",             0,    None, True, True, "mmol/L",  "Bicarbonate"                                ),
    ("FiO2",             0,    100,  True, True, "%",       "Fraction of inspired oxygen"                ),
    ("pH",               0,    14,   True, True, "pH",      None                                         ),
    ("PaCO2",            0,    None, True, True, "mm Hg",   "Partial pressure of CO₂ from arterial blood"),
    ("SaO2",             0,    100,  True, True, "%",       "Oxygen saturation from arterial blood"      ),
    ("AST",              0,    None, True, True, "IU/L",    "Aspartate transaminase"                     ),
    ("BUN",              0,    None, True, True, "mg/dL",   "Blood urea nitrogen"                        ),
    ("Alkalinephos",     0,    None, True, True, "IU/L",    "Alkaline phosphatase"                       ),
    ("Calcium",          0,    None, True, True, "mg/dL",   None                                         ),
    ("Chloride",         0,    None, True, True, "mmol/L",  None                                         ),
    ("Creatinine",       0,    None, True, True, "mg/dL",   None                                         ),
    ("Bilirubin_direct", 0,    None, True, True, "mg/dL",   "Bilirubin direct"                           ),
    ("Glucose",          0,    None, True, True, "mg/dL",   "Serum glucose"                              ),
    ("Lactate",          0,    None, True, True, "mg/dL",   "Lactic acid"                                ),
    ("Magnesium",        0,    None, True, True, "mmol/dL", None                                         ),
    ("Phosphate",        0,    None, True, True, "mg/dL",   None                                         ),
    ("Potassium",        0,    None, True, True, "mmol/L",  None                                         ),
    ("Bilirubin_total",  0,    None, True, True, "mg/dL",   "Total bilirubin"                            ),
    ("TroponinI",        0,    None, True, True, "ng/mL",   "Troponin I"                                 ),
    ("Hct",              0,    100,  True, True, "%",       "Hematocrit"                                 ),
    ("Hgb",              0,    None, True, True, "g/dL",    "Hemoglobin"                                 ),
    ("PTT",              0,    None, True, True, "seconds", "partial thromboplastin time"                ),
    ("WBC",              0,    None, True, True, "10³/µL",  "Leukocyte count"                            ),
    ("Fibrinogen",       0,    None, True, True, "mg/dL",   None                                         ),
    ("Platelets",        0,    None, True, True, "10³/µL",  "Platelet count"                             ),
    # Outcome (column 41)
    (
        "SepsisLabel",      None, None, True, True, "bool",
        ("For sepsis patients, SepsisLabel is 1 if t≥tsepsis−6"
        " and 0 if t<tsepsis−6. For non-sepsis patients, SepsisLabel is 0.")
    ),
]  # fmt: skip
TIMESERIES_METADATA_SCHEMA = {
    "variable"        : pl.String,
    "lower_bound"     : pl.Float32,
    "upper_bound"     : pl.Float32,
    "lower_inclusive" : pl.Boolean,
    "upper_inclusive" : pl.Boolean,
    "unit"            : pl.String,
    "description"     : pl.String,
}  # fmt: skip
STATIC_COVARIATES_METADATA = [
    ("patient"    , None, None,  None, None  , None   , "Patient identifier"                        ),
    # Demographics (columns 35-40)
    ("Age"        ,    0,  100, False, True  , "years", "Years (100 for patients 90 or above)"      ),
    ("Gender"     , None, None, True , True  ,  "cat" , "Female (0) or Male (1)"                    ),
    ("Unit1"      ,    0,    1, True , True  , "MICU" , "Administrative identifier for ICU unit"    ),
    ("Unit2"      ,    0,    1, True , True  , "SICU" , "Administrative identifier for ICU unit"    ),
    ("HospAdmTime", None, None, True , False , "h"    , "Hours between hospital admit and ICU admit"),
]  # fmt: skip
STATIC_COVARIATES_METADATA_SCHEMA = {
    "variable"        : pl.String,
    "lower_bound"     : pl.Float32,
    "upper_bound"     : pl.Float32,
    "lower_inclusive" : pl.Boolean,
    "upper_inclusive" : pl.Boolean,
    "unit"            : pl.String,
    "description"     : pl.String,
}  # fmt: skip
TIMESERIES_SCHEMA = {
    "patient": pl.Int64,
    "time": pl.Duration(time_unit="ms"),
    **{
        name: pl.Boolean if name == "SepsisLabel" else pl.Float32
        for name, *_ in TIMESERIES_METADATA
        if name not in {"patient", "time"}
    },
}
STATIC_COVARIATES_SCHEMA = {
    "patient"     : pl.Int64,
    "Age"         : pl.Float32,
    "Gender"      : pl.Categorical,
    "Unit1"       : pl.Boolean,
    "Unit2"       : pl.Boolean,
    "HospAdmTime" : pl.Duration(time_unit="ms"),
}  # fmt: skip
RAWDATA_SCHEMA = {
    **{
        name: pl.Float32
        for name, *_ in TIMESERIES_METADATA
        if name not in {"patient", "time", "SepsisLabel"}
    },
    "Age"         : pl.Float32,
    "Gender"      : pl.Categorical,
    "Unit1"       : pl.Int8,
    "Unit2"       : pl.Int8,
    "HospAdmTime" : pl.Float32,
    "ICULOS"      : pl.Int32,
    "SepsisLabel" : pl.Int8,
}  # fmt: skip

type Key = Literal[
    "timeseries",
    "timeseries_metadata",
    "static_covariates",
    "static_covariates_metadata",
    "raw_timeseries",
    "raw_metadata",
]


class PhysioNet2019(PolarsDataset[Key]):
    r"""Physionet Challenge 2019.

    Each training data file provides a table with measurements over time. Each column of the table
    provides a sequence of measurements over time (e.g., heart rate over several hours), where the
    header of the column describes the measurement. Each row of the table provides a collection of
    measurements at the same time (e.g., heart rate and oxygen level at the same time).

    The table is formatted in the following way:

    | HR  | O2Sat | Temp | ... | HospAdmTime | ICULOS | SepsisLabel |
    |-----|-------|------|-----|-------------|--------|-------------|
    | NaN | NaN   | NaN  | ... | -50         | 1      | 0           |
    | 86  | 98    | NaN  | ... | -50         | 2      | 0           |
    | 75  | NaN   | NaN  | ... | -50         | 3      | 1           |
    | 99  | 100   | 35.5 | ... | -50         | 4      | 1           |

    There are 40 predictor columns, including vital signs, laboratory values, and demographics.
    The final column, `SepsisLabel`, is 1 from six hours before sepsis onset and 0 otherwise.
    Entries of NaN (not a number)
    indicate that there was no recorded measurement of a variable at the time interval.
    """

    SOURCE_URL = r"https://physionet.org/files/challenge-2019/1.0.0/training/"
    r"""URL from which the dataset can be downloaded."""
    INFO_URL = r"https://physionet.org/content/challenge-2019/1.0.0/"
    r"""URL containing additional information about the dataset."""

    rawdata_files = ["training_setA.zip", "training_setB.zip"]
    rawdata_hashes = {
        "training_setA.zip": "sha256:47289077b688bddea07d847917dc9dfb47bd08f229a03741d0a4de23a91dfa28",
        "training_setB.zip": "sha256:5dd0475d1ec9c1f81c7dd8b192321063b9fbb1c8a342ecfded1b024b9cc13c2a",
    }
    r"""Aggregated digests of ZIP member names and uncompressed contents."""
    rawdata_schema = RAWDATA_SCHEMA

    table_names = [  # pyright: ignore[reportAssignmentType]
        "timeseries",
        "timeseries_metadata",
        "static_covariates",
        "static_covariates_metadata",
        "raw_timeseries",
        "raw_metadata",
    ]
    table_schemas = {  # pyright: ignore[reportAssignmentType]
        "timeseries"                 : TIMESERIES_SCHEMA,
        "timeseries_metadata"        : TIMESERIES_METADATA_SCHEMA,
        "static_covariates"          : STATIC_COVARIATES_SCHEMA,
        "static_covariates_metadata" : STATIC_COVARIATES_METADATA_SCHEMA,
        "raw_timeseries"             : TIMESERIES_SCHEMA,
        "raw_metadata"               : STATIC_COVARIATES_SCHEMA,
    }  # fmt: skip
    table_shapes = {  # pyright: ignore[reportAssignmentType]
        "timeseries"                 : (1_552_210, 37),
        "timeseries_metadata"        :        (35,  7),
        "static_covariates"          :    (40_336,  6),
        "static_covariates_metadata" :         (5,  7),
        "raw_timeseries"             : (1_552_210, 37),
        "raw_metadata"               :    (40_336,  6),
    }  # fmt: skip

    def read_patient_file(
        self, archive: ZipFile, /, *, compressed_file: str
    ) -> pl.DataFrame:
        r"""Read a single patient file from the archive."""
        with archive.open(compressed_file) as file:
            validate_csv_header(file, self.rawdata_schema, separator="|")
            return (
                pl
                .read_csv(
                    file,
                    separator="|",
                    schema=self.rawdata_schema,
                    null_values={"Unit1": "NaN", "Unit2": "NaN"},
                )
                .fill_nan(None)
                .with_columns(
                    pl.col(column).cast(pl.Boolean)
                    for column in ("Unit1", "Unit2", "SepsisLabel")
                )
            )

    def _get_frame(self, fname: str, /) -> pl.DataFrame:
        with (
            ZipFile(self.rawdata_paths[fname], "r") as archive,
            tqdm(archive.namelist()) as iter_archive,
        ):
            iter_archive.set_description(f"Loading patient data from {fname}")
            pattern = re.compile(r"^p(?P<ID>\d{6})\.psv$")
            frames: list[pl.DataFrame] = []

            for compressed_file in iter_archive:
                match = pattern.match(compressed_file)
                if not match:
                    msg = f"Unexpected file in archive: {compressed_file!r}"
                    raise ValueError(msg)
                record_id = int(match.group("ID"))
                frames.append(
                    self.read_patient_file(
                        archive, compressed_file=compressed_file
                    ).with_columns(pl.lit(record_id, dtype=pl.Int64).alias("patient"))
                )
        self.LOGGER.info("Concatenating DataFrames")
        return pl.concat(frames)

    def _clean_all_rawdatasets(self) -> None:
        table = pl.concat([self._get_frame(fname) for fname in self.rawdata_files])

        self.LOGGER.info("Creating Timeseries Table.")
        ts = (
            table
            .with_columns(
                (pl.col("ICULOS").cast(pl.Int64) * 3_600_000)
                .cast(pl.Duration(time_unit="ms"))
                .alias("time")
            )
            .select(*TIMESERIES_SCHEMA)
            .sort("patient", "time")
        )

        self.LOGGER.info("Removing outliers from timeseries.")
        ts = B.polars.remove_outliers(ts, self.timeseries_metadata)

        self.LOGGER.info("Creating Static_Covariates Table.")
        self.LOGGER.info("Validating Static_Covariates is constant.")
        static_columns = list(STATIC_COVARIATES_SCHEMA)[1:]
        for column in static_columns:
            nonconstant_values = (
                table
                .group_by("patient")
                .agg(pl.col(column).drop_nulls().n_unique().alias("n_unique"))
                .filter(pl.col("n_unique").gt(1))
            )
            if nonconstant_values.height:
                raise ValueError(f"Column {column} is not constant for each patient.")
        md = (
            table
            .group_by("patient", maintain_order=True)
            .agg(pl.col(column).drop_nulls().first() for column in static_columns)
            .sort("patient")
        )

        self.LOGGER.info("Removing outliers from static_covariates.")
        md = B.polars.remove_outliers(md, self.static_covariates_metadata)

        self.LOGGER.info("Finalizing static_covariates table.")
        md = (
            md
            .with_columns(
                pl.col("HospAdmTime").mul(3_600_000).cast(pl.Duration(time_unit="ms")),
                pl.col("Gender").replace_strict(
                    {"0": "female", "1": "male"},
                    return_dtype=pl.Categorical,
                ),
            )
            .select(*STATIC_COVARIATES_SCHEMA)
            .sort("patient")
        )

        self.serialize_table(ts, self.dataset_paths["raw_timeseries"])
        self.serialize_table(md, self.dataset_paths["raw_metadata"])

    def clean_table(self, key: Key, /) -> pl.DataFrame | None:
        match key:
            case "timeseries_metadata":
                return pl.DataFrame(
                    TIMESERIES_METADATA,
                    schema=TIMESERIES_METADATA_SCHEMA,
                    orient="row",
                )
            case "static_covariates_metadata":
                return pl.DataFrame(
                    STATIC_COVARIATES_METADATA,
                    schema=STATIC_COVARIATES_METADATA_SCHEMA,
                    orient="row",
                )
            case "timeseries":
                self.LOGGER.info("Removing outliers from timeseries.")
                return B.polars.remove_outliers(
                    self.raw_timeseries, self.timeseries_metadata
                )
            case "static_covariates":
                self.LOGGER.info("Removing outliers from static_covariates.")
                return B.polars.remove_outliers(
                    self.raw_metadata, self.static_covariates_metadata
                )
            case "raw_timeseries" | "raw_metadata":
                return self._clean_all_rawdatasets()
            case _:
                raise KeyError(f"Unknown table: {key!r} not in {self.table_names}")

    def get_rawdata_file(self, fname: str, /) -> None:
        r"""Download a single rawdata file."""
        # Map training_setA.zip -> training_setA/
        folder = Path(fname).with_suffix("").name + "/"
        url = f"{self.SOURCE_URL}{folder}"
        path = self.rawdata_paths[fname]
        self.LOGGER.info("Downloading %s from %s", fname, url)
        remote.download_directory_to_zip(url, path, add_toplevel_dir=False)

    def validate_rawdata_file(
        self, fname: str, /, *, errors: ErrorHandler.Mode = "warn"
    ) -> bool:
        r"""Compare a raw data archive's contents with its reference digest."""
        path = self.rawdata_paths[fname]
        if not path.exists():
            ErrorHandler(errors).emit(f"Raw data file does not exist: {path!s}")
            return False

        expected_hash = self.rawdata_hashes.get(fname)
        self.LOGGER.info("Validating %r against hash %s", fname, expected_hash)
        actual_hash = hash_zip_contents(path)
        return validate_hash(actual_hash, expected_hash, errors=errors)
