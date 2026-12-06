#!/bin/sh
docker build --provenance=false -t yubi-challenge . && docker run --rm -v "$(pwd)/outputs:/app/outputs" yubi-challenge
