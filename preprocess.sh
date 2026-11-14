#!/usr/bin/env bash

# Twitter - 1 day
python -m preprocess.pipeline --dataset twitter --raw-file data/raw/twitter/dataset.txt --output-directory data/twitter --observation-time 86400 --prediction-time 1296000

# Twitter - 2 days
python -m preprocess.pipeline --dataset twitter --raw-file data/raw/twitter/dataset.txt --output-directory data/twitter --observation-time 172800 --prediction-time 1296000

# APS - 3 years
python -m preprocess.pipeline --dataset aps --raw-file data/raw/aps/dataset.txt --output-directory data/aps --observation-time 1095 --prediction-time 7305

# APS - 5 years
python -m preprocess.pipeline --dataset aps --raw-file data/raw/aps/dataset.txt --output-directory data/aps --observation-time 1826 --prediction-time 7305

# Weibo - 0.5 hour
python -m preprocess.pipeline --dataset weibo --raw-file data/raw/weibo/dataset.txt --output-directory data/weibo --observation-time 1800 --prediction-time 86400

# Weibo - 1 hour
python -m preprocess.pipeline --dataset weibo --raw-file data/raw/weibo/dataset.txt --output-directory data/weibo --observation-time 3600 --prediction-time 86400
