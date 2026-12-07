#!/usr/bin/env bash
# Copies the Python layer of each library into the tuskanny package:
#   <kannolo>/python/kannolo  ->  python/tuskanny/kannolo
#   <seismic>/python/seismic  ->  python/tuskanny/seismic
#   <tachiom>/python/tachiom  ->  python/tuskanny/tachiom
#
# Each layer imports its native part with a relative import (`from ._kannolo import ...`). The
# `tuskanny` package maps those names to its own native submodules, so the files are used as they
# are.
#
# The source of each library follows its dependency in Cargo.toml, so the Python files always come
# from the same version as the Rust code:
#   kannolo = { path = "../kannolo", ... }                      copies from that checkout;
#   kannolo = { git = "https://...", tag = "v0.19.0", ... }     downloads that tag.
#
# The copies are committed, so a plain clone builds without running this. CI runs it and fails if
# the committed copies differ from the pinned versions. Run it after changing a dependency in
# Cargo.toml, or a library's Python files in a local checkout.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# The value of `key = "..."` in the line of `lib` in the [dependencies] section of Cargo.toml, or
# nothing.
dep_field() {
    local lib="$1" key="$2"
    awk '/^\[/ { in_deps = ($0 == "[dependencies]") } in_deps' "$here/Cargo.toml" |
        grep -E "^$lib[[:space:]]*=" | grep -oE "$key[[:space:]]*=[[:space:]]*\"[^\"]*\"" |
        head -n 1 | sed -E 's/.*"([^"]*)"/\1/' || true
}

for lib in kannolo seismic tachiom; do
    path="$(dep_field "$lib" path)"
    git_url="$(dep_field "$lib" git)"
    tag="$(dep_field "$lib" tag)"
    if [ -n "$path" ]; then
        checkout="$here/$path"
        from="$checkout"
    elif [ -n "$git_url" ] && [ -n "$tag" ]; then
        checkout="$tmp/$lib"
        git clone --quiet --depth 1 --branch "$tag" "$git_url" "$checkout" 2>/dev/null
        from="$git_url@$tag"
    else
        echo "Cargo.toml: $lib must be a path dependency or a git dependency with a tag" >&2
        exit 1
    fi
    src="$checkout/python/$lib"
    dst="$here/python/tuskanny/$lib"
    [ -d "$src" ] || { echo "no Python layer at $src" >&2; exit 1; }
    rm -rf "$dst"
    mkdir -p "$dst"
    find "$src" -maxdepth 1 -type f \( -name '*.py' -o -name '*.pyi' -o -name 'py.typed' \) \
        -exec cp {} "$dst/" \;
    echo "copied $lib's Python layer from $from"
done
