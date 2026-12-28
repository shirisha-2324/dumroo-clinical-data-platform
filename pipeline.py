import argparse, hashlib, json, re
from pathlib import Path
import pandas as pd

DIABETES_CODE = "44054006"
HBA1C_CODE = "4548-4"
MIN_COUNT = 10

audit = []

def log(table, reason, count):
    if count:
        audit.append({"table": table, "reason": reason, "rows": int(count)})
        print(f"{table}: removed {count} rows - {reason}")

def clean_text(s):
    return s.astype("string").str.strip()

def parse_dates(s):
    return pd.to_datetime(s, errors="coerce", utc=True).dt.tz_localize(None)
    
def fake_id(x):
    return "P" + hashlib.sha256(str(x).encode()).hexdigest()[:12]

def load_patients(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    print("patients raw:", len(df))
    df = df.replace("", pd.NA)
    before = len(df)
    df = df.drop_duplicates(subset=["Id"], keep="first")
    log("patients", "duplicate patient id", before - len(df))
    before = len(df)
    df = df[df["Id"].notna() & df["BIRTHDATE"].notna()]
    log("patients", "missing id or birthdate", before - len(df))
    df["birthdate"] = parse_dates(df["BIRTHDATE"])
    before = len(df)
    df = df[df["birthdate"].notna()]
    log("patients", "invalid birthdate", before - len(df))
    out = pd.DataFrame({
        "patient_id": df["Id"].map(fake_id),
        "birth_year": df["birthdate"].dt.year,
        "gender": clean_text(df["GENDER"]).str.upper(),
        "race": clean_text(df["RACE"]).str.lower(),
        "ethnicity": clean_text(df["ETHNICITY"]).str.lower(),
        "marital": clean_text(df["MARITAL"]).str.upper(),
    })
    id_map = dict(zip(df["Id"], out["patient_id"]))
    birth = dict(zip(out["patient_id"], df["birthdate"]))
    return out, id_map, birth
    
GENERICS = ["metformin", "insulin", "glipizide", "glyburide",
            "lisinopril", "amlodipine", "atorvastatin", "aspirin"]

def generic_name(x):
    t = str(x).lower()
    for g in GENERICS:
        if g in t:
            return g
    return re.sub(r"[^a-z ]", "", t).split()[0] if t.strip() else None

def load_conditions(path, id_map):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    print("conditions raw:", len(df))
    df = df.replace("", pd.NA)
    before = len(df)
    df = df.drop_duplicates()
    log("conditions", "exact duplicate", before - len(df))
    before = len(df)
    df = df[df["PATIENT"].isin(id_map)]
    log("conditions", "unknown patient", before - len(df))
    df["start_date"] = parse_dates(df["START"])
    before = len(df)
    df = df[df["start_date"].notna() & df["CODE"].notna()]
    log("conditions", "invalid date or missing code", before - len(df))
    return pd.DataFrame({
        "patient_id": df["PATIENT"].map(id_map),
        "start_date": df["start_date"].dt.date,
        "code": clean_text(df["CODE"]),
        "description": clean_text(df["DESCRIPTION"]).str.lower(),
    })

def load_medications(path, id_map):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    print("medications raw:", len(df))
    df = df.replace("", pd.NA)
    before = len(df)
    df = df.drop_duplicates()
    log("medications", "exact duplicate", before - len(df))
    before = len(df)
    df = df[df["PATIENT"].isin(id_map)]
    log("medications", "unknown patient", before - len(df))
    df["start_date"] = parse_dates(df["START"])
    before = len(df)
    df = df[df["start_date"].notna() & df["DESCRIPTION"].notna()]
    log("medications", "invalid date or missing drug", before - len(df))
    return pd.DataFrame({
        "patient_id": df["PATIENT"].map(id_map),
        "start_date": df["start_date"].dt.date,
        "drug": df["DESCRIPTION"].map(generic_name),
        "code": clean_text(df["CODE"]),
    })
    
def load_observations(path, id_map):
    cols = ["DATE", "PATIENT", "CODE",
            "DESCRIPTION", "VALUE", "UNITS", "TYPE"]
    df = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=cols)
    print("observations raw:", len(df))
    df = df.replace("", pd.NA)
    before = len(df)
    df = df.drop_duplicates()
    log("observations", "exact duplicate", before - len(df))
    before = len(df)
    df = df[df["PATIENT"].isin(id_map)]
    log("observations", "unknown patient", before - len(df))
    df["date"] = parse_dates(df["DATE"])
    df["value"] = pd.to_numeric(df["VALUE"], errors="coerce")
    before = len(df)
    df = df[df["date"].notna() & df["value"].notna() & df["CODE"].notna()]
    log("observations", "invalid date, value or code", before - len(df))
    df["unit"] = clean_text(df["UNITS"]).str.lower()
    # HbA1c: mmol/mol -> %
    m = (df["CODE"] == HBA1C_CODE) & (df["unit"] == "mmol/mol")
    df.loc[m, "value"] = df.loc[m, "value"] / 10.929 + 2.15
    df.loc[df["CODE"] == HBA1C_CODE, "unit"] = "%"
    # Glucose: mmol/L -> mg/dL
    m = df["DESCRIPTION"].str.contains("Glucose", na=False) & (df["unit"] == "mmol/l")
    df.loc[m, "value"] = df.loc[m, "value"] * 18.0
    df.loc[m, "unit"] = "mg/dl"
    return pd.DataFrame({
        "patient_id": df["PATIENT"].map(id_map),
        "date": df["date"].dt.date,
        "category": clean_text(df["TYPE"]).str.lower(),
        "code": clean_text(df["CODE"]),
        "description": clean_text(df["DESCRIPTION"]).str.lower(),
        "value": df["value"],
        "unit": df["unit"],
    })
    
def build_cohort(patients, conditions, meds, obs, birth):
    diab = conditions[conditions["code"] == DIABETES_CODE]
    diab = diab.groupby("patient_id")["start_date"].min().rename("diabetes_date")
    met = meds[meds["drug"] == "metformin"]
    met = met.groupby("patient_id")["start_date"].min().rename("index_date")
    cohort = pd.concat([diab, met], axis=1, join="inner").reset_index()
    cohort["diabetes_date"] = pd.to_datetime(cohort["diabetes_date"])
    cohort["index_date"] = pd.to_datetime(cohort["index_date"])
    before = len(cohort)
    cohort = cohort[cohort["index_date"] >= cohort["diabetes_date"]]
    log("cohort", "metformin before diabetes", before - len(cohort))
    cohort["age_at_index"] = [
        (d - birth[p]).days // 365
        for p, d in zip(cohort["patient_id"], cohort["index_date"])]
    before = len(cohort)
    cohort = cohort[cohort["age_at_index"] >= 18]
    log("cohort", "age under 18", before - len(cohort))
    cohort = cohort.merge(patients, on="patient_id", how="left")
    hba1c = obs[obs["code"] == HBA1C_CODE].copy()
    hba1c["date"] = pd.to_datetime(hba1c["date"])
    rows = []
    for _, r in cohort.iterrows():
        h = hba1c[hba1c["patient_id"] == r["patient_id"]]
        base = h[(h["date"] >= r["index_date"] - pd.Timedelta(days=180)) &
                 (h["date"] <= r["index_date"] + pd.Timedelta(days=30))]
        follow = h[(h["date"] >= r["index_date"] + pd.Timedelta(days=90)) &
                   (h["date"] <= r["index_date"] + pd.Timedelta(days=365))]
        if base.empty or follow.empty:
            continue
        b = base.iloc[(base["date"] - r["index_date"]).abs().argsort()[:1]].iloc[0]
        f = follow.iloc[(follow["date"] - (r["index_date"] +
             pd.Timedelta(days=180))).abs().argsort()[:1]].iloc[0]
        rows.append({**r.to_dict(), "baseline_hba1c": b["value"],
                     "followup_hba1c": f["value"],
                     "hba1c_change": f["value"] - b["value"]})
    out = pd.DataFrame(rows)
    log("cohort", "no baseline or followup HbA1c", len(cohort) - len(out))
    return out

def suppress(df, group_cols):
    g = df.groupby(group_cols).agg(
        n=("patient_id", "count"),
        mean_change=("hba1c_change", "mean")).reset_index()
    g.loc[g["n"] < MIN_COUNT, ["n", "mean_change"]] = pd.NA
    return g
    
def find_file(folder, name):
    for p in Path(folder).glob("*.csv"):
        if p.name.lower() == name:
            return p
    raise FileNotFoundError(f"{name} not found in {folder}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    patients, id_map, birth = load_patients(
        find_file(args.data, "patients.csv"))
    conditions = load_conditions(
        find_file(args.data, "conditions.csv"), id_map)
    meds = load_medications(
        find_file(args.data, "medications.csv"), id_map)
    obs = load_observations(
        find_file(args.data, "observations.csv"), id_map)
    patients.to_csv(out / "patients_clean.csv", index=False)
    conditions.to_csv(out / "conditions_clean.csv", index=False)
    meds.to_csv(out / "medications_clean.csv", index=False)
    obs.to_csv(out / "observations_clean.csv", index=False)
    cohort = build_cohort(patients, conditions, meds, obs, birth)
    cohort.to_csv(out / "cohort.csv", index=False)
    print("\nCOHORT SIZE:", len(cohort))
    if len(cohort) >= MIN_COUNT:
        print("Mean HbA1c change:", round(cohort["hba1c_change"].mean(), 3))
        print("Median HbA1c change:", round(cohort["hba1c_change"].median(), 3))
        print(suppress(cohort, ["gender"]))
        print(suppress(cohort, ["race"]))
    else:
        print("Result suppressed: cohort smaller than", MIN_COUNT)
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    print("Saved cleaned files and audit.json to", out)

if __name__ == "__main__":
    main()
