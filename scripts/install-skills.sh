#!/bin/sh
# Install parslbox's agent skills into whichever agent harnesses are present.
#
# Each skill directory under skills/ is self-contained. OpenCode 2.7.0+
# also receives the /pbx command automatically; Claude Code uses the skill
# directly. Default is a symlink into this repo; --copy makes a snapshot.
#
#   scripts/install-skills.sh                 detected harnesses, symlink
#   scripts/install-skills.sh --harness claude,opencode
#   scripts/install-skills.sh --all           every known harness, creating dirs
#   scripts/install-skills.sh --copy          frozen copies instead of links
#   scripts/install-skills.sh --list          what is detected and installed
#   scripts/install-skills.sh --check         exit 1 if anything is missing/stale
#   scripts/install-skills.sh --uninstall     remove only what this script put there
#
# Pure POSIX sh, like sync-skill-docs.sh -- it has to run on a login node with
# nothing installed yet.
set -eu

repo_root=$(cd "$(dirname "$0")/.." && pwd)
marker=.installed-by-parslbox
opencode_root=${XDG_CONFIG_HOME:-$HOME/.config}/opencode
command_src="$repo_root/commands/opencode/pbx.md"
command_dst="$opencode_root/commands/pbx.md"
command_receipt="$opencode_root/commands/.pbx.md.installed-by-parslbox"

# Lists below are newline-separated and iterated with IFS set to newline:
# a home directory with a space in it would otherwise field-split into bogus
# targets and the script would write to the wrong place reporting success.
NL='
'
default_ifs=$IFS

# harness key : directory it scans, relative to $HOME
harness_dirs() {
    cat <<'TABLE'
claude      .claude/skills
opencode    .config/opencode/skills
codex       .codex/skills
agents      .agents/skills
cursor      .cursor/skills
gemini      .gemini/skills
pi          .pi/agent/skills
copilot     .copilot/skills
amp         .config/agents/skills
kiro        .kiro/skills
kilo        .config/kilo/skills
factory     .factory/skills
trae        .trae/skills
kimi        .kimi/skills
devin       .config/devin/skills
TABLE
}

# OpenCode can discover the same skill ID from several locations.
skills() {
    for d in "$repo_root"/skills/*/; do
        if [ -f "$d/SKILL.md" ]; then basename "$d"; fi
    done
}

dir_for() {
    if [ "$1" = opencode ]; then
        printf '%s\n' "$opencode_root/skills"
        return
    fi
    harness_dirs | while read -r key rel; do
        if [ "$key" = "$1" ]; then printf '%s\n' "$HOME/$rel"; fi
    done
}

# Shell interpolation on earlier OpenCode releases also processed user arguments.
# Require a stable release with template-only interpolation; never guess on failure.
opencode_supports_command() {
    version=$(opencode --version 2>/dev/null) || return 1
    printf '%s\n' "$version" | awk '
        NR > 1 { exit 1 }
        {
            sub(/^opencode[[:space:]]+/, "")
            sub(/^v/, "")
            if ($0 !~ /^[0-9]+\.[0-9]+\.[0-9]+$/) exit 1
            split($0, v, ".")
            supported = v[1] > 2 || (v[1] == 2 && v[2] >= 7)
        }
        END { if (NR != 1 || !supported) exit 1 }
    '
}

command_is_link() {
    [ -L "$command_dst" ] && [ "$(readlink "$command_dst")" = "$command_src" ]
}

# Record the exact installed text, not just an ownership flag. If someone
# edits a copied command, neither a reinstall nor uninstall should replace it.
command_is_copy() {
    [ ! -L "$command_dst" ] && [ -f "$command_dst" ] &&
        [ ! -L "$command_receipt" ] && [ -f "$command_receipt" ] &&
        cmp -s "$command_dst" "$command_receipt"
}

manage_opencode_command() {
    case "$mode" in
    list)
        state=missing
        if command_is_link; then state="linked -> $command_src"
        elif command_is_copy; then
            if cmp -s "$command_dst" "$command_src"; then state=copy; else state='stale copy'; fi
        elif [ -e "$command_dst" ] || [ -L "$command_dst" ]; then state='not ours'; fi
        printf '    /pbx  %s (%s)\n' "$state" "$command_dst"
        ;;
    uninstall)
        if command_is_link; then
            rm "$command_dst"; printf 'removed %s\n' "$command_dst"
        elif command_is_copy; then
            rm "$command_dst" "$command_receipt"; printf 'removed %s\n' "$command_dst"
        fi
        ;;
    check|install)
        if ! opencode_supports_command; then
            echo 'Skipping OpenCode /pbx: OpenCode 2.7.0 or newer must be on PATH. The pbx skill does not require the slash command.' >&2
            if [ "$mode" = check ]; then rc=1; fi
            if command_is_link || command_is_copy; then
                echo "An existing managed /pbx command remains at $command_dst; do not use it on an older OpenCode version." >&2
                rc=1
            fi
            return
        fi
        if [ "$mode" = check ]; then
            if command_is_link && [ -f "$command_dst" ]; then return; fi
            if command_is_copy && cmp -s "$command_dst" "$command_src"; then return; fi
            echo "Missing, stale, or unmanaged OpenCode /pbx command: $command_dst" >&2
            rc=1
            return
        fi
        if [ "$pbx_installed" -ne 1 ]; then
            echo 'Skipping OpenCode /pbx because the bundled pbx skill was not installed.' >&2
            rc=1
            return
        fi
        if [ -e "$command_dst" ] || [ -L "$command_dst" ]; then
            if ! command_is_link && ! command_is_copy; then
                echo "Refusing to replace $command_dst (not an unmodified ParslBox command)" >&2
                rc=1
                return
            fi
        fi
        if [ -e "$command_receipt" ] || [ -L "$command_receipt" ]; then
            if ! command_is_copy; then
                echo "Refusing to replace $command_receipt (not an active ParslBox receipt)" >&2
                rc=1
                return
            fi
        fi
        [ -f "$command_src" ] || { echo "Missing command source: $command_src" >&2; rc=1; return; }
        mkdir -p "$opencode_root/commands"
        if [ "$copy" -eq 1 ]; then
            if command_is_link; then rm "$command_dst"; fi
            cp "$command_src" "$command_dst"
            cp "$command_src" "$command_receipt"
            printf 'copied  %s\n' "$command_dst"
        else
            if command_is_link; then return; fi
            if command_is_copy; then rm "$command_dst" "$command_receipt"; fi
            ln -s "$command_src" "$command_dst"
            printf 'linked  %s -> %s\n' "$command_dst" "$command_src"
        fi
        ;;
    esac
}

mode=install
copy=0
selection=
force_all=0

while [ $# -gt 0 ]; do
    case "$1" in
        --harness) selection=$(printf '%s' "$2" | tr ',' ' '); shift 2 ;;
        --harness=*) selection=$(printf '%s' "${1#*=}" | tr ',' ' '); shift ;;
        --all) force_all=1; shift ;;
        --copy) copy=1; shift ;;
        --list) mode=list; shift ;;
        --check) mode=check; shift ;;
        --uninstall) mode=uninstall; shift ;;
        -h|--help) sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

targets=
if [ -n "$selection" ]; then
    for key in $selection; do
        d=$(dir_for "$key")
        [ -n "$d" ] || { echo "unknown harness: $key" >&2; exit 2; }
        targets="$targets$key:$d$NL"
    done
else
    targets=$(harness_dirs | while read -r key rel; do
        d="$HOME/$rel"
        present=0
        if [ -d "$d" ]; then present=1; fi
        if [ "$key" = opencode ]; then
            d="$opencode_root/skills"
            present=0
            if [ -d "$opencode_root" ]; then present=1; fi
        fi
        if [ "$force_all" -eq 1 ] || [ "$present" -eq 1 ]; then printf '%s:%s\n' "$key" "$d"; fi
    done)
fi

if [ -z "$targets" ] && [ "$mode" != list ]; then
    echo "No agent harness directories found under $HOME." >&2
    echo "Name one explicitly: --harness claude   (or --all to create them)" >&2
    exit 1
fi

installed_dirs=
rc=0

IFS=$NL
for entry in $targets; do
    IFS=$default_ifs
    key=${entry%%:*}
    dir=${entry#*:}

    if [ "$mode" = list ]; then
        if [ -d "$dir" ]; then state=present; else state="-"; fi
        printf '%-10s %-34s %s\n' "$key" "${dir#"$HOME"/}" "$state"
        for s in $(skills); do
            if [ -L "$dir/$s" ]; then
                printf '    %-18s -> %s\n' "$s" "$(readlink "$dir/$s")"
            elif [ -d "$dir/$s" ]; then
                printf '    %-18s %s\n' "$s" "$([ -f "$dir/$s/$marker" ] && echo "copy" || echo "not ours")"
            fi
        done
        if [ "$key" = opencode ]; then manage_opencode_command; fi
        IFS=$NL
        continue
    fi

    pbx_installed=0
    for s in $(skills); do
        src="$repo_root/skills/$s"
        dst="$dir/$s"

        case "$mode" in
        uninstall)
            if [ -L "$dst" ] && [ "$(readlink "$dst")" = "$src" ]; then
                rm "$dst"; echo "removed $dst"
            elif [ -d "$dst" ] && [ -f "$dst/$marker" ]; then
                rm -rf "$dst"; echo "removed $dst"
            fi
            ;;
        check)
            if [ -L "$dst" ] && [ "$(readlink "$dst")" = "$src" ]; then
                :
            elif [ -d "$dst" ] && [ -f "$dst/$marker" ]; then
                :
            else
                echo "missing: $dst" >&2; rc=1
            fi
            ;;
        install)
            mkdir -p "$dir"
            if [ -L "$dst" ]; then
                if [ "$(readlink "$dst")" = "$src" ]; then
                    rm "$dst"
                else
                    echo "refusing to replace $dst (symlink to $(readlink "$dst"))" >&2
                    rc=1
                    continue
                fi
            elif [ -d "$dst" ]; then
                if [ -f "$dst/$marker" ]; then
                    rm -rf "$dst"
                else
                    echo "refusing to replace $dst (not installed by this script)" >&2
                    rc=1
                    continue
                fi
            elif [ -e "$dst" ]; then
                echo "refusing to replace $dst (not an installed skill directory)" >&2
                rc=1
                continue
            fi
            if [ "$copy" -eq 1 ]; then
                cp -R "$src" "$dst"
                : > "$dst/$marker"
                echo "copied  $dst"
            else
                ln -s "$src" "$dst"
                echo "linked  $dst -> $src"
            fi
            installed_dirs="$installed_dirs$key$NL"
            if [ "$s" = pbx ]; then pbx_installed=1; fi
            ;;
        esac
    done
    if [ "$key" = opencode ]; then manage_opencode_command; fi
    IFS=$NL
done
IFS=$default_ifs

# OpenCode chooses one definition per skill ID; Copied versions can diverge.
if [ "$mode" = install ]; then
    hits=
    n=0
    for key in opencode claude agents; do
        case "$NL$installed_dirs" in
            *"$NL$key$NL"*)
                path=$(dir_for "$key")
                case "$path" in "$HOME"/*) path="~/${path#"$HOME"/}" ;; esac
                hits="$hits    $path$NL"
                n=$((n + 1))
                ;;
        esac
    done
    if [ "$n" -gt 1 ]; then
        printf '\nWARNING: OpenCode discovers skills in more than one installed directory:\n%s' "$hits"
        echo '  OpenCode uses one definition per skill ID. Reinstall all copied locations together'
        echo '  so a stale copy does not hide an update.'
    fi
fi

exit "$rc"
