#!/usr/bin/env bash
# Runs the renderer tests in the dev image (docker/dev.Dockerfile), so nothing
# but Docker is needed on the host.
#
#   docker/test.sh <group>                        ./test.sh <group> (clippy and tests)
#   docker/test.sh <group> -- <cargo test args>   one cargo test run, for a single test
#   docker/test.sh fmt                            cargo fmt --all --check
#   docker/test.sh shell                          bash in the container
#
# <group> is core, c, python or js. Examples:
#   docker/test.sh js
#   docker/test.sh core -- --test layers
#   docker/test.sh core -- --lib <name>
#
# The working tree is mounted at /src, the cargo registry in the volume
# r3v-cargo and the build output in the volume r3v-target. The container runs
# as the calling user, so files it writes to the tree belong to you.

set -euo pipefail

usage() {
    sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 1
}

# The image of this tag is built from docker/dev.Dockerfile when missing;
# `docker rmi r3v-renderer-dev` makes the next run rebuild it.
image=r3v-renderer-dev
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

if [[ $# -eq 0 ]]; then
    usage
fi
group=$1
shift

case "$group" in
    core) features="" ;;
    c | python | js) features=$group ;;
    fmt | shell) features="" ;;
    *) usage ;;
esac

# Everything after the group is cargo test arguments, behind a `--`
cargo_args=()
use_cargo=0
if [[ $# -gt 0 ]]; then
    case "$group" in
        core | c | python | js) ;;
        *)
            echo "docker/test.sh $group takes no arguments" >&2
            exit 1
            ;;
    esac
    if [[ $1 != -- ]]; then
        echo "expected -- before the cargo test arguments, got: $1" >&2
        exit 1
    fi
    shift
    cargo_args=("$@")
    use_cargo=1
fi

if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker build -t "$image" -f "$root/docker/dev.Dockerfile" "$root/docker"
fi

# The command run in the container
script='
set -euo pipefail
# The Vulkan loader complains without it
export XDG_RUNTIME_DIR=/tmp/xdg-runtime
mkdir -p -m 700 "$XDG_RUNTIME_DIR"
# lavapipe, the software Vulkan driver (the file name has the architecture in it)
export VK_ICD_FILENAMES=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json)
group=$1
features=$2
use_cargo=$3
shift 3
if [[ $group == js ]]; then
    npm ci --prefix tests/js
fi
case "$group" in
    fmt) exec cargo fmt --all --check ;;
    shell) exec bash ;;
esac
if ((use_cargo)); then
    RUSTFLAGS="-D warnings" exec cargo test --no-default-features --features="$features" "$@"
fi
exec ./test.sh "$group"
'

tty=()
if [[ -t 0 && -t 1 ]]; then
    tty=(-it)
elif [[ $group == shell ]]; then
    echo "shell needs a terminal" >&2
    exit 1
fi

exec docker run --rm "${tty[@]}" \
    --user "$(id -u):$(id -g)" \
    -v "$root":/src \
    -v r3v-cargo:/cargo \
    -v r3v-target:/target \
    "$image" \
    bash -c "$script" bash "$group" "$features" "$use_cargo" "${cargo_args[@]}"
