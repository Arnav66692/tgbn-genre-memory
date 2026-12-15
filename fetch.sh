#!/bin/sh
# Fetch exact byte ranges of tgbn-genre v1. Never unpack test labels in validation mode.
set -eu
case "${1:-validation}" in
    validation|final) mode=${1:-validation} ;;
    *) echo 'usage: sh fetch.sh [validation|final] [data-directory]' >&2; exit 2 ;;
esac
root=${2:-data}
mkdir -p "$root"
url='https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb/tgbn-genre.zip'
fetch() {
    file=$root/$3
    if [ ! -f "$file" ]; then
        curl --retry 3 --fail --silent --show-error --range "$1-$2" \
            --header 'If-Match: "6257d49c4403d4b696e3cc0ec509b444"' "$url" -o "$file.part"
        test "$(wc -c < "$file.part")" -eq "$(($2-$1+1))"
        mv "$file.part" "$file"
    fi
}
fetch 0 115540635 edges.def
if [ "$mode" = final ]; then
    fetch 115540636 154066445 labels-full.def
else
    fetch 115540636 149540635 labels.def
fi
