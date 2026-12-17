# Challenge container for SwissBeatsNet (journal branch). Built and run by the
# organisers with:  python run_model.py -d test_data -m model -o test_outputs
#
# Base image: pinned by tag. The digest could not be resolved offline from this
# machine (no docker socket access); resolve it with
#   docker pull nvcr.io/nvidia/pytorch:24.01-py3 && docker inspect --format='{{index .RepoDigests 0}}' nvcr.io/nvidia/pytorch:24.01-py3
# and replace the tag with `nvcr.io/nvidia/pytorch@sha256:<digest>` before the
# final S7.4 dry run so the image cannot drift between the dry run and the shot.
FROM nvcr.io/nvidia/pytorch:24.01-py3
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y python3.10-venv && apt-get clean && rm -rf /var/lib/apt/lists/*

## DO NOT EDIT these 3 lines.
RUN mkdir /challenge
COPY ./ /challenge
WORKDIR /challenge

# Determinism and a quiet, writable runtime: hash seed fixed, cuBLAS workspace
# fixed (required by torch.use_deterministic_algorithms), matplotlib (imported
# transitively by team/utils.py) pointed at a writable cache, no .pyc writes.
ENV PYTHONHASHSEED=0 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    MPLCONFIGDIR=/tmp/sbn_mpl \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# install packages into pip (we have tried conda before but that failed on the challenge setup)
# requirements.txt pins every package except numpy (see the S7.4 report: pin it
# before the shot). --no-deps is NOT used because the base image's torch build
# must be replaced by the pinned torch==2.5.1 wheel and its own dependencies.
RUN pip install --upgrade pip && pip install -r requirements.txt

# Fail the build, not the shot, if the model path cannot be imported. Two steps
# so a failing build names its side: the journal path (src.container) first,
# then the anchor's team_code import chain (wandb/hydra/matplotlib).
RUN python -c "import src.container.journal_model; print('journal model path importable')"
RUN python -c "import team_code; print('team_code (anchor + journal dispatch) importable')"
