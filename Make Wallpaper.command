#!/bin/zsh
# Double-click in Finder. With arguments, run the CLI directly instead.
emulate -L zsh
set -eu
export PATH="/usr/local/bin:/opt/homebrew/bin:$HOME/.local/bin:$PATH"
script="${0:A:h}/ellipse_wallpaper.py"
if ! python3 -c 'import PIL, numpy, cv2, numba' 2>/dev/null; then
    print -u2 'The required Python packages are missing. See README.md for installation.'
    exit 1
fi
if (( $# )); then
    exec python3 "$script" "$@"
fi

input=$(/usr/bin/osascript -e 'POSIX path of (choose file with prompt "Choose a photo, illustration or ellipse scene")') || exit 0
frame=$(/usr/bin/osascript <<'APPLESCRIPT'
set views to {"Full image — 4K long edge", "Phone — 2160 × 3840", "Desktop — 3840 × 2160"}
set selectedView to choose from list views with title "Ellipse Wallpaper" with prompt "Choose a frame. Phone and desktop crop from the center." default items {item 1 of views}
if selectedView is false then return "Cancel"
return item 1 of selectedView
APPLESCRIPT
) || exit 0
case "$frame" in
    Phone*) dims=(--size 2160x3840); tag=Phone ;;
    Desktop*) dims=(--size 3840x2160); tag=Desktop ;;
    Full*) dims=(--long-edge 3840); tag=Full ;;
    *) exit 0 ;;
esac

stem="${input:r}-${tag}-4K"
out="$stem.png"
i=1
while [[ -e "$out" || -e "${out:r}.npz" ]]; do
    (( ++i ))
    out="$stem-$i.png"
done
python3 "$script" "$input" "${dims[@]}" -o "$out"
/usr/bin/open -R "$out"
