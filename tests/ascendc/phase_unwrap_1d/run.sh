#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
op=${here##*/}
: "${ASCEND_HOME_PATH:?Load CANN set_env.sh first}"
helper=ascendc/scripts/soc_ops.py
mode=${1:-all}

case "$mode" in
    all|build)
        unset ASCEND_CUSTOM_OPP_PATH OIL_GAS_OPS_RUN_PKG OIL_GAS_OPS_SKIP_EXT
        # CANN 9.0 splits the kernel JSON path at ".o". Avoid a dotted random suffix.
        mkdir -p output
        dest=$(mktemp -d "$PWD/output/$op-XXXXXXXX")
        ;;
    test)
        read -r active < "output/active-$op" || { echo "Run bash $here/run.sh build first" >&2; exit 1; }
        if [[ "$active" != "$op"-* || "$active" == */* ]]; then
            echo "Invalid installation. Run bash $here/run.sh build first." >&2
            exit 2
        fi
        dest="$PWD/output/$active"
        ;;
    *) echo "Usage: bash $here/run.sh [all|build|test] [all|precision|perf]" >&2; exit 2 ;;
esac

soc=$(python3 "$helper" detect)
export OIL_GAS_OPS_OUTPUT_DIR="$dest/packages"
wheel_dir=$(python3 "$helper" wheel-dir "$soc")
if [[ "$mode" != test ]]; then
    bash build.sh --soc="$soc" --ops="$op" -j16
    opp=$(python3 "$helper" run-package "$soc")
    shopt -s nullglob
    wheel=("$wheel_dir"/cann_"${soc}"_oil_gas_ops-*.whl)
    if [[ ! -f "$opp" || ${#wheel[@]} != 1 ]]; then
        echo "Expected one OPP and one wheel under $dest/packages for $soc" >&2
        exit 1
    fi
    bash "$opp" --quiet --install-path="$dest/opp"
    python3 -m pip install --no-index --no-deps --ignore-installed --target "$dest/site" "${wheel[0]}"
    test -f "$dest/opp/vendors/customize/op_api/lib/libcust_opapi.so"
    compgen -G "$dest/site/${op}_npu*.so" >/dev/null
    # Keep the example and ST entry points usable with the isolated OPP.
    mkdir "$dest/sdk"
    platform="$(uname -m)-linux"
    ln -s "$ASCEND_HOME_PATH/include" "$ASCEND_HOME_PATH/$platform" "$dest/opp" "$dest/sdk/"
    # The wheel directory identifies the target family, CANN version and torch_npu ABI.
    echo "$wheel_dir" > "$dest/build-target"
    echo "${dest##*/}" > "$dest/active"
    mv "$dest/active" "output/active-$op"
    if [[ "$mode" == build ]]; then exit 0; fi
elif [[ ! -f "$dest/build-target" || "$(<"$dest/build-target")" != "$wheel_dir" ]]; then
    echo "SoC, CANN or torch_npu changed. Rebuild with run.sh build." >&2
    exit 1
fi

export ASCEND_CUSTOM_OPP_PATH="$dest/opp/vendors/customize"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$ASCEND_HOME_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$dest/site${PYTHONPATH:+:$PYTHONPATH}"
export "OIL_GAS_OPS_${op^^}_IMPL=ascendc" "OIL_GAS_OPS_REQUIRE_ASCENDC_${op^^}=1"
out=$(mktemp -d "$PWD/output/results.XXXXXXXX")
echo "Results: $out"
python3 -Bu "$here/test_$op.py" --mode "${2:-all}" --install-dir "$dest" --output "$out" 2>&1 | tee "$out/validation.log"
