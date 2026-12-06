docker build --provenance=false -t yubi-challenge .; if ($?) { docker run --rm -v "${PWD}/outputs:/app/outputs" yubi-challenge }
