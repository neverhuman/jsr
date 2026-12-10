#!/usr/bin/env bash
# Cut a release: the whole v6.0.0 sequence in one fail-closed script (docs/release.md).
#
#   ops/release/cut.sh build   # assemble and sign dist/ from the tagged commit; publishes nothing
#   ops/release/cut.sh publish NOTES.md
#                              # push the tag, prerelease, verify a fresh download and the installer,
#                              # then promote to Latest and verify releases/latest/download/install.sh
#
# Preconditions (checked): a clean tree at origin/main, a signed tag v<crate version> on HEAD made with
# the release key, and the release surface agreeing on the version (python/ultra/tests/test_release_versions.py).
# Inputs from the environment:
#   MAC_BIN        isosyll built on macOS arm64 at this commit (`ops/release/build.sh aarch64-apple-darwin`)
#   MODEL_TARBALL  the model archive to ship, with MODEL_TARBALL.sig beside it (verified, then renamed)
#   EXTRA_ASSETS   optional space-separated files shipped as-is (e.g. phone_head-v1.safetensors)
#   SIGNING_KEY    release private key (default ~/.ssh/ultra_release_signing_ed25519)
#   GLIBC_TARGET_DIR / CARGO_TARGET_DIR  build dirs (one per lane, reused)
#   CUT_REBUILD=1  rebuild an existing tag that is on origin/main but no longer its head (build only)
set -Eeuo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
die() { printf 'cut: %s\n' "$*" >&2; exit 1; }
say() { printf '==> %s\n' "$*"; }

repo=neverhuman/jsr
signer=219957145+neverhumanbot@users.noreply.github.com
signers=$root/docs/ultra/releases/allowed_signers
key=${SIGNING_KEY:-$HOME/.ssh/ultra_release_signing_ed25519}
version=$(sed -n 's/^version = "\(.*\)"/\1/p' crates/isosyll/Cargo.toml | head -n 1)
tag=v$version
dist=${DIST_DIR:-$root/dist}

preflight() {
	if ! git diff --quiet || ! git diff --cached --quiet; then die "working tree is dirty"; fi
	git fetch -q origin main
	if [[ ${CUT_REBUILD:-0} == 1 ]]; then
		git merge-base --is-ancestor HEAD origin/main || die "CUT_REBUILD: HEAD is not on origin/main"
	else
		[[ $(git rev-parse HEAD) == $(git rev-parse origin/main) ]] || die "HEAD is not origin/main"
	fi
	[[ $(git rev-parse "$tag^{commit}" 2>/dev/null) == $(git rev-parse HEAD) ]] ||
		die "signed tag $tag must point at HEAD; create it with the release key (docs/release.md)"
	git -c gpg.ssh.allowedSignersFile="$signers" verify-tag "$tag" >/dev/null 2>&1 ||
		die "tag $tag is not signed by a key in allowed_signers"
	(cd python/ultra && python3 -m pytest -q -p no:cacheprovider tests/test_release_versions.py >/dev/null) ||
		die "release surface disagrees on $version (run python/ultra/tests/test_release_versions.py)"
}

sign_verify() { # file
	ssh-keygen -q -Y sign -f "$key" -n file "$1" </dev/null
	ssh-keygen -Y verify -f "$signers" -I "$signer" -n file -s "$1.sig" <"$1" >/dev/null 2>&1 ||
		die "signature check failed for $1"
}

build() {
	preflight
	[[ -f $key ]] || die "no signing key at $key"
	[[ -f ${MAC_BIN:-} ]] || die "MAC_BIN must name the macOS arm64 isosyll built at $(git rev-parse --short=12 HEAD)"
	strings "$MAC_BIN" | grep -F "$(git rev-parse HEAD)" >/dev/null || die "MAC_BIN was not built from HEAD"
	[[ -f ${MODEL_TARBALL:-} && -f $MODEL_TARBALL.sig ]] || die "MODEL_TARBALL (and its .sig) must be set"
	ssh-keygen -Y verify -f "$signers" -I "$signer" -n file -s "$MODEL_TARBALL.sig" <"$MODEL_TARBALL" >/dev/null 2>&1 ||
		die "MODEL_TARBALL signature does not verify"
	rm -rf "$dist" && mkdir -p "$dist"
	say "Linux builds"
	DIST_DIR=$dist bash ops/release/build.sh x86_64-unknown-linux-musl aarch64-unknown-linux-musl
	DIST_DIR=$dist bash ops/release/build-glibc.sh
	DIST_DIR=$dist bash ops/release/build.sh --package aarch64-apple-darwin "$MAC_BIN"
	for t in "$dist"/isosyll-"$tag"-*.tar.gz; do
		tar -xzOf "$t" --wildcards '*/bin/isosyll' | strings | grep -F "$(git rev-parse --short=12 HEAD)" >/dev/null ||
			die "$t does not embed HEAD"
	done
	say "SBOM"
	just sbom >/dev/null
	tar -C target/sbom --transform "s#^\.#isosyll-$tag-sbom#" -czf "$dist/isosyll-$tag-sbom.tar.gz" .
	say "model, installer, keys"
	cp "$MODEL_TARBALL" "$dist/isosyll-$tag-model.tar.gz"
	for f in ${EXTRA_ASSETS:-}; do cp "$f" "$dist/"; done
	cp install.sh "$signers" "$dist/"
	ssh-keygen -y -f "$key" | awk '{print $1, $2}' >"$dist/.pub.check"
	grep -qF "$(cat "$dist/.pub.check")" "$signers" || die "signing key is not the one in allowed_signers"
	cp "$key.pub" "$dist/isosyll-release-signing.pub" && rm -f "$dist/.pub.check"
	DIST_DIR=$dist bash ops/release/sums.sh >/dev/null
	say "signing"
	for f in "$dist"/*; do [[ $f == *.sig ]] || sign_verify "$f"; done
	(cd "$dist" && sha256sum -c --quiet SHA256SUMS) || die "SHA256SUMS does not match dist/"
	say "dist/ ready: $(find "$dist" -maxdepth 1 -type f | wc -l) files for $tag"
}

publish() { # notes
	local notes=$1 check=$dist/.verify
	[[ -f $notes ]] || die "publish needs a release-notes file"
	preflight
	[[ -f $dist/SHA256SUMS.sig ]] || die "run '$0 build' first"
	(cd "$dist" && sha256sum -c --quiet SHA256SUMS) || die "dist/ changed since build"
	git push -q origin "$tag"
	say "prerelease $tag"
	local assets
	mapfile -t assets < <(find "$dist" -maxdepth 1 -type f | sort)
	gh release create "$tag" -R "$repo" --verify-tag --prerelease --notes-file "$notes" \
		--title "$(head -n 1 "$notes" | sed 's/^# *//')" "${assets[@]}"
	say "verify a fresh download"
	rm -rf "$check" && mkdir -p "$check/dl"
	gh release download "$tag" -R "$repo" -D "$check/dl"
	diff <(cd "$dist" && find . -maxdepth 1 -type f -exec sha256sum {} + | sort -k2) \
		<(cd "$check/dl" && find . -maxdepth 1 -type f -exec sha256sum {} + | sort -k2) >/dev/null ||
		die "downloaded assets differ from dist/"
	say "installer smoke test (pinned $tag)"
	curl -fsSL "https://github.com/$repo/releases/download/$tag/install.sh" |
		sh -s -- --prefix "$check/pinned" --version "$tag" >/dev/null
	"$check/pinned/bin/isosyll" --version | grep -E "^isosyll ${version//./\\.} " >/dev/null || die "installed binary is not $version"
	"$check/pinned/bin/isosyll" model verify --model "$check/pinned/share/isosyll/model" >/dev/null ||
		die "installed model fails verify"
	say "promote to Latest"
	gh release edit "$tag" -R "$repo" --prerelease=false --latest >/dev/null
	curl -fsSL "https://github.com/$repo/releases/latest/download/install.sh" |
		sh -s -- --prefix "$check/latest" >/dev/null
	"$check/latest/bin/isosyll" --version | grep -E "^isosyll ${version//./\\.} " >/dev/null ||
		die "releases/latest/download/install.sh does not install $version"
	say "$tag is Latest; installer verified (pinned and latest)"
}

case ${1:-} in
build) build ;;
publish) publish "${2:-}" ;;
*) sed -n '2,17p' "$0"; exit 2 ;;
esac
