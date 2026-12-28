"""Which hospital does each tissue source site code of TCGA stand for?   python hospitals_sites.py   tissueSourceSite.tsv -> source_sites.csv

The table of the National Cancer Institute (tissueSourceSite.tsv, https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables) gives a hospital one code for each
kind of cancer, and writes the name of the same hospital in several ways. Names of one hospital are joined here; in doubt two names are joined, because a hospital that
is called new must be new. Companies, tissue banks and study groups that gather tissue from several hospitals are left out. Made before any image was read.
"""
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SEVERAL = ("Asterand", "ILSBio", "Indivumed", "Cureline", "Proteogenex", "Global Bioclinical", "International Genomics", "Capital Biosciences", "Cambridge BioSource", "Molecular Response",
           "ABS - Research Metrics Pakistan", "PROCURE", "Gynecologic Oncology Group", "Alliance", "Washington University - CALGB", "Ontario Institute for Cancer Research",
           "Institute of Human Virology Nigeria", "TGen", "Translational Genomics", "NCH", "Test For lcml")
JOIN = [  # (pattern, hospital)
    (r"IUPUI", "Indiana University"), (r"Lahey", "Lahey Clinic"), (r"Cleveland Clinic", "Cleveland Clinic"), (r"University of Chicago", "University of Chicago"), (r"University of Miami", "University of Miami"),
    (r"Southwestern", "UT Southwestern"), (r"Baylor", "Baylor"), (r"BC Cancer|British Columbia", "BC Cancer Agency"), (r"Harvard|Brigham", "Harvard hospitals"),
    (r"Case Western|St\.? Joseph's Hospital", "Case Western and St. Joseph's, Phoenix"), (r"St\.? Joseph's Medical", "St. Joseph's, Maryland"), (r"Christiana", "Christiana Care"), (r"Heidelberg|Thoraxklinik", "Heidelberg"),
    (r"^Duke", "Duke"), (r"Emory", "Emory University"), (r"Besta", "Besta, Milan"), (r"Fox Chase", "Fox Chase"), (r"Greenville", "Greenville"), (r"Gundersen", "Gundersen Lutheran"), (r"^Hartford", "Hartford Hospital"),
    (r"Mayo", "Mayo Clinic"), (r"MD Anderson", "MD Anderson"), (r"Sloan Kettering|MSKCC", "Memorial Sloan Kettering"), (r"Michigan", "University of Michigan"),
    (r"^NCI |National Institutes of Health", "National Institutes of Health"), (r"Ohio State", "Ohio State University"), (r"University Health Network|Princess Margaret|Toronto Western", "University Health Network, Toronto"),
    (r"Roswell", "Roswell Park"), (r"Colorado Denver", "University of Colorado Denver"), (r"UCSF|San Francisco", "UCSF"), (r"^UNC$|North Carolina", "University of North Carolina"),
    (r"University of Hawaii", "University of Hawaii"), (r"University of Kansas", "University of Kansas"), (r"Vanderbilt", "Vanderbilt University"), (r"Alabama", "University of Alabama"),
    (r"CHUV", "CHUV, Lausanne"), (r"NYU", "New York University"), (r"Rush University", "Rush University"), (r"^Washington University", "Washington University in St. Louis"), (r"^Yale", "Yale University")]


def hospital(name: str) -> str:
    if name.lower().startswith(tuple(s.lower() for s in SEVERAL)):
        return ""
    return next((h for p, h in JOIN if re.search(p, name, re.I)), name)


if __name__ == "__main__":
    t = pd.read_csv(HERE / "tissueSourceSite.tsv", sep="\t", dtype=str, keep_default_na=False).rename(columns=lambda c: c.strip("\ufeff"))
    t = pd.DataFrame({"code": t["TSS Code"].str.strip(), "source_site": t["Source Site"].str.strip(), "study": t["Study Name"].str.strip()})
    t["hospital"] = t.source_site.map(hospital)
    assert t.code.is_unique
    t.to_csv(HERE / "source_sites.csv", index=False, lineterminator="\n")
    print(f"{len(t)} codes, {t.source_site.nunique()} names, {t[t.hospital != ''].hospital.nunique()} hospitals; {(t.hospital == '').sum()} codes of companies, banks and study groups left out")
