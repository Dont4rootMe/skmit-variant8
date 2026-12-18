#!/bin/bash
set -eu
rank=${OMPI_COMM_WORLD_LOCAL_RANK:?}
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    IFS=, read -ra cards <<< "$CUDA_VISIBLE_DEVICES"
    if (( ${#cards[@]} == 1 )); then rank=0; fi
    export CUDA_VISIBLE_DEVICES=${cards[$rank]:?}
fi
exec "$@"
