#!/bin/bash
set -euo pipefail

rm -rf build/
mkdir -p build

echo "Build Started!"
echo

xcodebuild \
  -project lara.xcodeproj \
  -scheme lara \
  -configuration Debug \
  -sdk iphoneos \
  -arch arm64e \
  CODE_SIGNING_ALLOWED=NO \
  CODE_SIGNING_REQUIRED=NO \
  CODE_SIGN_IDENTITY="" \
  CODE_SIGN_ENTITLEMENTS="Config/lara.entitlements" \
  OTHER_LDFLAGS="-framework IOKit" \
  archive \
  -archivePath "$PWD/build/lara.xcarchive" 2>&1 | tee "$PWD/build/xcodebuild.log" | xcpretty

APP_PATH="$PWD/build/lara.xcarchive/Products/Applications/lara.app"
if [ ! -d "$APP_PATH" ]; then
  echo "Missing app at $APP_PATH"
  exit 1
fi
rm -rf "$PWD/build/Payload"
mkdir -p "$PWD/build/Payload"
cp -R "$APP_PATH" "$PWD/build/Payload/"

if ! command -v ldid >/dev/null 2>&1; then
  echo "ERROR: ldid not installed. Install with: brew install ldid" >&2
  exit 1
fi

# Build the race-test helper and its metallib into the app bundle. This is a
# plain CLI Mach-O, not a target in the Xcode project, so it stays out of the
# normal app build (and can be signed with the same entitlements below).
FW="$PWD/build/Payload/lara.app/Frameworks"
mkdir -p "$FW"
xcrun --sdk iphoneos metal -c "$PWD/scripts/gpuworker.metal" -o "$PWD/build/gpuworker.air"
xcrun --sdk iphoneos metallib "$PWD/build/gpuworker.air" -o "$FW/gpuworker.metallib"
xcrun --sdk iphoneos clang -arch arm64e \
  -isysroot "$(xcrun --sdk iphoneos --show-sdk-path)" \
  -fobjc-arc -O2 -I"$PWD/lara/gpu" \
  -framework Foundation -framework Metal \
  "$PWD/scripts/gpuworker.m" -o "$FW/gpuworker"
chmod +x "$FW/gpuworker"
ldid -SConfig/lara.entitlements "$FW/gpuworker"

# Share Extension client: iOS launches this as its own task, which is the
# only second-process path available to an iLoader-signed (sandboxed) app.
EXT="$PWD/build/Payload/lara.app/PlugIns/GPUCanary.appex"
mkdir -p "$EXT"
xcrun --sdk iphoneos clang -arch arm64e \
  -isysroot "$(xcrun --sdk iphoneos --show-sdk-path)" \
  -fobjc-arc -fapplication-extension -O2 -I"$PWD/lara/gpu" \
  -framework UIKit -framework Foundation -framework Metal -lextension \
  -Wl,-e,_NSExtensionMain \
  "$PWD/GPUCanary/GPUCanaryViewController.m" -o "$EXT/GPUCanary"
cp "$PWD/GPUCanary/Info.plist" "$EXT/Info.plist"
cp "$FW/gpuworker.metallib" "$EXT/gpuworker.metallib"
printf 'APPL????' > "$EXT/PkgInfo"
ldid -SConfig/gpucanary.entitlements "$EXT/GPUCanary"

plutil -replace UIFileSharingEnabled -bool YES "$PWD/build/Payload/lara.app/Info.plist"

ldid -SConfig/lara.entitlements "$PWD/build/Payload/lara.app/lara"
(cd "$PWD/build" && /usr/bin/zip -qry lara.ipa Payload)

echo
echo "build successful!"
echo "ipa at: build/lara.ipa"
exit 0
