const { spawn } = require("child_process");

function runSCS2(args) {
  const python = process.platform === "win32" ? "python" : "python3";
  // -P (safe_path, Python 3.11+): keep the caller's cwd off sys.path so a
  // workspace-local cds2 package cannot shadow the installed one.
  const proc = spawn(python, ["-P", "-m", "cds2.cli", ...args], {
    stdio: "inherit",
  });
  proc.on("error", (error) => {
    console.error(
      `error: could not launch Python (${error.message}); install Python 3.11+ and the scientific-computing-system-2.0 package`,
    );
    process.exitCode = 1;
  });
  proc.on("close", (code) => {
    if (process.exitCode === undefined) {
      process.exitCode = code === null ? 1 : code;
    }
  });
}

module.exports = { runSCS2 };

if (require.main === module) {
  runSCS2(process.argv.slice(2));
}
