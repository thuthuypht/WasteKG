# WasteKG: Ontology-Enhanced Waste Sorting Assistance & Recyclables Exchange

This repository contains code and ontology artifacts for the manuscript:
"Ontology-Enhanced Waste Sorting Assistance and Online Recyclables Exchange Using On-Device Computer Vision".

## Structure
- populate_wastekg_from_datasets.py : Downloads + converts TACO and RealWaste into WasteKG (OWL)
- wastekg_experiments.py : Runs retrieval evaluation (B0–B2, O1–O3)
- marketplace_query_set.csv : Query set + relevance rule IDs
- WasteKG_TACO_RealWaste.owl : Base ontology (schema + small examples)

## Setup
pip install -r requirements.txt

## Build KG
python populate_wastekg_from_datasets.py --base_owl WasteKG_TACO_RealWaste.owl --out_owl WasteKG_TACO_RealWaste_populated.owl --data_dir datasets

## Run experiments
python wastekg_experiments.py --owl WasteKG_TACO_RealWaste_populated.owl --queries marketplace_query_set.csv --out outputs
