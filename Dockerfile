# Milcy-algorithm Reproducible Execution Container (Python 3.11 + C99 6DoF)
#
# ==============================================================================
# OpenFOAM Version Pinning & CFD Reproduction Notes (Ref: docs/PAPER_VERIFICATION_AND_LIMITATIONS.md)
# ==============================================================================
# This image provides the complete Python 3.11 + C99 6DoF + VLM + Origami +
# figure/verification environment (no OpenFOAM binaries required for VLM/6DoF
# search, tests, benchmarks, sensitivity, cost, or figure regeneration).
#
# For OpenFOAM CFD calibration (§5.3) and ASME GCI / pimpleFoam V&V (§5.1, §5.1.2),
# the repository data were generated with pinned OpenFOAM versions:
#   - Primary unified 21-case calibration & CSG V&V (§5.1, §5.1.2, §5.3, §5.5):
#       OpenFOAM v1912 (ESI / Debian package `openfoam` or `opencfd/openfoam-default:1912`)
#       Turbulence model: kOmegaSSTLM
#   - Independent HPC Phase B reference run (§5.1.1):
#       OpenFOAM v2512 (`opencfd/openfoam-default:2512`)
#
# To run OpenFOAM calibration or V&V in a pinned OpenFOAM v1912 container:
#   docker run --rm -v "$(pwd)":/workspace -w /workspace \
#     opencfd/openfoam-default:1912 bash -lc "\
#       source /usr/lib/openfoam/openfoam1912/etc/bashrc && \
#       python3 tools/calibrate_from_openfoam.py \
#         --work-dir /tmp/openfoam_cal --end-time 200 --workers 2 \
#         --turbulence-model kOmegaSSTLM --surface-refinement-level 6"
#
# Quick reproduction commands for this image:
#   docker build -t milcy-algorithm:repro .
#   docker run --rm milcy-algorithm:repro make test
#   docker run --rm milcy-algorithm:repro make verify
#   docker run --rm -v "$(pwd)/docs":/app/docs milcy-algorithm:repro make paper
# ==============================================================================

FROM python:3.11.2-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    MPLBACKEND=Agg \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System toolchain: gcc/build-essential is required for the C99 6DoF RK4 kernel
# (milcy/aero/flight_6dof_c99.py); make/git support Makefile workflows and provenance.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    git \
    make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install strictly pinned Python dependencies first for Docker layer caching
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir setuptools==80.9.0 wheel==0.45.1 \
    && pip install --no-cache-dir -r /app/requirements.lock

# Copy repository source and install milcy-algorithm without altering pinned deps
COPY . /app
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e .

CMD ["make", "verify"]
