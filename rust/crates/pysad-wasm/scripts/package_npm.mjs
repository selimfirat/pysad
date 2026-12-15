import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(scriptDir, "../../../..");
const rustDir = path.join(repoRoot, "rust");
const outDir = path.join(rustDir, "dist-npm");
const nodeIn = path.join(rustDir, "target", "wasm-node");
const webIn = path.join(rustDir, "target", "wasm-web");

function readWorkspaceVersion() {
  const toml = readFileSync(path.join(rustDir, "Cargo.toml"), "utf8");
  const match = toml.match(/^version\s*=\s*"([^"]+)"/m);
  if (!match) {
    throw new Error("Could not find workspace version in rust/Cargo.toml");
  }
  return match[1];
}

function copyTarget(src, dst) {
  if (!existsSync(src)) {
    throw new Error(`Missing wasm-pack output directory: ${src}`);
  }
  cpSync(src, dst, {
    recursive: true,
    filter: (entry) => {
      const base = path.basename(entry);
      return base !== ".gitignore" && base !== "package.json";
    },
  });
}

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });

copyTarget(nodeIn, path.join(outDir, "node"));
copyTarget(webIn, path.join(outDir, "web"));

cpSync(path.join(repoRoot, "rust", "crates", "pysad-wasm", "README.md"), path.join(outDir, "README.md"));
cpSync(path.join(repoRoot, "LICENSE"), path.join(outDir, "LICENSE"));

const version = readWorkspaceVersion();
const pkg = {
  name: "pysad",
  version,
  description:
    "WebAssembly bindings for PySAD streaming anomaly detection (Node.js, browsers, and edge runtimes).",
  license: "BSD-3-Clause",
  homepage: "https://github.com/selimfirat/pysad",
  repository: {
    type: "git",
    url: "git+https://github.com/selimfirat/pysad.git",
  },
  keywords: [
    "anomaly-detection",
    "streaming",
    "outlier-detection",
    "time-series",
    "webassembly",
    "wasm",
  ],
  main: "./node/pysad_wasm.js",
  module: "./web/pysad_wasm.js",
  types: "./web/pysad_wasm.d.ts",
  exports: {
    ".": {
      node: "./node/pysad_wasm.js",
      default: "./web/pysad_wasm.js",
    },
    "./node": {
      types: "./node/pysad_wasm.d.ts",
      default: "./node/pysad_wasm.js",
    },
    "./web": {
      types: "./web/pysad_wasm.d.ts",
      default: "./web/pysad_wasm.js",
    },
  },
  files: ["node/", "web/", "README.md", "LICENSE"],
};

writeFileSync(path.join(outDir, "package.json"), JSON.stringify(pkg, null, 2) + "\n", "utf8");
console.log(`Assembled universal npm package pysad@${version} in ${outDir}`);
