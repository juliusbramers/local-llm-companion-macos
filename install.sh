#!/bin/sh
set -eu

# local-llm standalone installer for Apple Silicon macOS (M1+, macOS 26+)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/juliusbramers/local-llm-companion-macos/main/install.sh | sh
#
# Environment overrides:
#   LOCAL_LLM_VERSION      Release tag to install (default: latest)
#   LOCAL_LLM_INSTALL_DIR  Destination directory (default: $HOME/.local/bin)
#   LOCAL_LLM_NO_INIT      Set to 1 to skip interactive `local-llm init`
#   LOCAL_LLM_REPO         GitHub repository (default: juliusbramers/local-llm-companion-macos)

REPO="${LOCAL_LLM_REPO:-juliusbramers/local-llm-companion-macos}"
VERSION="${LOCAL_LLM_VERSION:-latest}"
INSTALL_DIR="${LOCAL_LLM_INSTALL_DIR:-$HOME/.local/bin}"
NO_INIT="${LOCAL_LLM_NO_INIT:-0}"
TARGET="aarch64-apple-darwin"
BINARY_NAME="local-llm"

# Terminal colors (disabled when not a TTY or NO_COLOR is set)
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    C_BOLD="$(printf '\033[1m')"
    C_DIM="$(printf '\033[2m')"
    C_GREEN="$(printf '\033[32m')"
    C_YELLOW="$(printf '\033[33m')"
    C_RED="$(printf '\033[31m')"
    C_CYAN="$(printf '\033[36m')"
    C_RESET="$(printf '\033[0m')"
else
    C_BOLD=""
    C_DIM=""
    C_GREEN=""
    C_YELLOW=""
    C_RED=""
    C_CYAN=""
    C_RESET=""
fi

info() {
    printf '%s==>%s %s\n' "$C_CYAN" "$C_RESET" "$1"
}

success() {
    printf '%s✓%s %s\n' "$C_GREEN" "$C_RESET" "$1"
}

warn() {
    printf '%s!%s %s\n' "$C_YELLOW" "$C_RESET" "$1" >&2
}

die() {
    printf '%serror:%s %s\n' "$C_RED" "$C_RESET" "$1" >&2
    exit 1
}

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        die "Required command not found: $1"
    fi
}

TMP_DIR=""
STAGED_BIN=""

cleanup() {
    if [ -n "$STAGED_BIN" ] && [ -e "$STAGED_BIN" ]; then
        rm -f "$STAGED_BIN"
    fi
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
}

trap cleanup EXIT INT TERM

check_platform() {
    OS_NAME="$(uname -s)"
    if [ "$OS_NAME" != "Darwin" ]; then
        die "local-llm only supports macOS (detected: $OS_NAME)."
    fi

    ARCH_NAME="$(uname -m)"
    if [ "$ARCH_NAME" != "arm64" ]; then
        die "local-llm requires Apple Silicon (arm64 / M1+); detected: $ARCH_NAME."
    fi

    need_cmd sw_vers
    OS_VERSION="$(sw_vers -productVersion)"
    OS_MAJOR="${OS_VERSION%%.*}"
    OS_REST="${OS_VERSION#*.}"
    if [ "$OS_REST" = "$OS_VERSION" ]; then
        OS_MINOR=0
    else
        OS_MINOR="${OS_REST%%.*}"
    fi

    case "$OS_MAJOR" in
        ''|*[!0-9]*)
            die "Unable to parse macOS version: $OS_VERSION"
            ;;
    esac
    case "$OS_MINOR" in
        ''|*[!0-9]*)
            OS_MINOR=0
            ;;
    esac

    if [ "$OS_MAJOR" -lt 26 ]; then
        die "local-llm requires macOS 26 or newer (detected macOS $OS_VERSION). macOS 26.4+ / 27+ is recommended."
    fi

    if [ "$OS_MAJOR" -eq 26 ] && [ "$OS_MINOR" -lt 4 ]; then
        warn "Detected macOS $OS_VERSION: oMLX works on macOS 26+, but Splash acceleration requires macOS 26.4+."
    fi
}

resolve_tag() {
    if [ "$VERSION" = "latest" ]; then
        LATEST_URL="https://github.com/${REPO}/releases/latest"
        EFFECTIVE_URL="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$LATEST_URL" 2>/dev/null || true)"
        case "$EFFECTIVE_URL" in
            */releases/tag/*)
                TAG="${EFFECTIVE_URL##*/releases/tag/}"
                ;;
            *)
                TAG="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
                    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
                    | head -n 1)"
                ;;
        esac
        if [ -z "$TAG" ]; then
            die "Could not resolve latest release tag for ${REPO}. Try setting LOCAL_LLM_VERSION=vX.Y.Z."
        fi
    else
        case "$VERSION" in
            v*) TAG="$VERSION" ;;
            *)  TAG="v$VERSION" ;;
        esac
    fi
}

path_contains() {
    case ":${PATH:-}:" in
        *":$1:"*) return 0 ;;
        *)        return 1 ;;
    esac
}

main() {
    printf '%s%s%s %s(%s)%s\n' "$C_BOLD" "local-llm installer" "$C_RESET" "$C_DIM" "$TARGET" "$C_RESET"

    need_cmd curl
    need_cmd tar
    need_cmd shasum
    need_cmd mktemp
    need_cmd uname

    check_platform
    resolve_tag

    ARCHIVE="${BINARY_NAME}-${TAG}-${TARGET}.tar.gz"
    CHECKSUM="${ARCHIVE}.sha256"
    BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
    ARCHIVE_URL="${BASE_URL}/${ARCHIVE}"
    CHECKSUM_URL="${BASE_URL}/${CHECKSUM}"

    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/local-llm-install.XXXXXX")"

    info "Downloading ${BINARY_NAME} ${TAG} (${TARGET})..."
    curl -fsSL "$ARCHIVE_URL" -o "${TMP_DIR}/${ARCHIVE}" \
        || die "Failed to download ${ARCHIVE_URL}"
    curl -fsSL "$CHECKSUM_URL" -o "${TMP_DIR}/${CHECKSUM}" \
        || die "Failed to download ${CHECKSUM_URL}"

    info "Verifying SHA-256 checksum..."
    (
        cd "$TMP_DIR"
        shasum -a 256 -c "$CHECKSUM" >/dev/null
    ) || die "SHA-256 checksum verification failed for ${ARCHIVE}."

    info "Extracting archive..."
    EXTRACT_DIR="${TMP_DIR}/extract"
    mkdir -p "$EXTRACT_DIR"
    tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$EXTRACT_DIR"

    BIN_SRC=""
    if [ -f "${EXTRACT_DIR}/${BINARY_NAME}" ]; then
        BIN_SRC="${EXTRACT_DIR}/${BINARY_NAME}"
    else
        BIN_SRC="$(find "$EXTRACT_DIR" -maxdepth 3 -type f -name "$BINARY_NAME" | head -n 1)"
    fi

    if [ -z "$BIN_SRC" ] || [ ! -f "$BIN_SRC" ]; then
        die "Release archive did not contain the '${BINARY_NAME}' binary."
    fi

    mkdir -p "$INSTALL_DIR"
    STAGED_BIN="${INSTALL_DIR}/.${BINARY_NAME}.tmp.$$"
    cp "$BIN_SRC" "$STAGED_BIN"
    chmod 0755 "$STAGED_BIN"
    mv -f "$STAGED_BIN" "${INSTALL_DIR}/${BINARY_NAME}"
    STAGED_BIN=""

    success "Installed ${BINARY_NAME} ${TAG} to ${INSTALL_DIR}/${BINARY_NAME}"

    if ! path_contains "$INSTALL_DIR"; then
        warn "${INSTALL_DIR} is not in your PATH."
        printf '\nAdd it to your shell profile (e.g. ~/.zshrc):\n'
        printf '  %sexport PATH="%s:$PATH"%s\n\n' "$C_BOLD" "$INSTALL_DIR" "$C_RESET"
    fi

    if [ "$NO_INIT" != "1" ] && [ -r /dev/tty ]; then
        printf '%sRun guided setup (`local-llm init`) now? [Y/n]:%s ' "$C_BOLD" "$C_RESET"
        if IFS= read -r REPLY < /dev/tty; then
            case "$REPLY" in
                ''|y|Y|yes|YES|Yes)
                    printf '\n'
                    "${INSTALL_DIR}/${BINARY_NAME}" init < /dev/tty
                    exit 0
                    ;;
            esac
        fi
    fi

    printf '\nNext steps:\n'
    printf '  %s  # Guided setup (hardware probe, runtime, model, API key, Tailscale)\n' "${BINARY_NAME} init"
    printf '  %s  # Inspect hardware, Metal limits, and service health\n' "${BINARY_NAME} doctor"
}

main "$@"
