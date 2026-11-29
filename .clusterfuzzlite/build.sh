#!/bin/bash -eu

uv pip install --system --no-cache --upgrade pyinstaller
uv pip install --system --no-cache .

for fuzzer in "$SRC"/pysad/scripts/*_fuzzer.py; do
  fuzzer_basename=$(basename -s .py "$fuzzer")
  fuzzer_package=${fuzzer_basename}.pkg

  pyinstaller --distpath "$OUT" --onefile --name "$fuzzer_package" \
    --collect-all numpy --collect-submodules scipy --collect-submodules sklearn --collect-submodules pysad \
    "$fuzzer"

  cat > "$OUT/$fuzzer_basename" <<EOF
#!/bin/sh
# LLVMFuzzerTestOneInput for fuzzer detection.
this_dir=\$(dirname "\$0")
ASAN_OPTIONS=\${ASAN_OPTIONS:-}:symbolize=1:external_symbolizer_path=\$this_dir/llvm-symbolizer:detect_leaks=0 \
"\$this_dir/$fuzzer_package" "\$@"
EOF
  chmod +x "$OUT/$fuzzer_basename"
done
