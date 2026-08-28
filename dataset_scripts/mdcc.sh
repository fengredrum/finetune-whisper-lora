#!/usr/bin/env bash

cd ..
mkdir -p datasets/mdcc && cd datasets/mdcc
wget https://huggingface.co/datasets/samcah/cantonese-asr/resolve/main/cantonese_dataset.zip
unzip cantonese_dataset.zip
rm cantonese_dataset.zip
