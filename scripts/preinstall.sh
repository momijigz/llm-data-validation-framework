#!/usr/bin/env bash
set -e

echo "Installing dependencies..."
pip install -e .

echo "Downloading spaCy model: en_core_web_trf..."
python -m spacy download en_core_web_trf

echo "Preinstall complete."
