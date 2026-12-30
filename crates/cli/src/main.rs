//! CLI frontend for `dexutils`.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use dexutils_dex::{DexContainer, ParseOptions};
use dexutils_smali::{SmaliOptions, emit_container, emit_module_to_dir};

#[derive(Debug, Parser)]
#[command(
    name = "dexutils",
    version,
    about = "Pure-Rust Android DEX parser and smali disassembler"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Decompile or disassemble DEX inputs into target formats.
    Decompile {
        #[command(subcommand)]
        target: DecompileTarget,
    },
}

#[derive(Debug, Subcommand)]
enum DecompileTarget {
    /// Disassemble DEX bytecode into `.smali` files.
    Smali(SmaliArgs),
}

#[derive(Debug, Args)]
struct SmaliArgs {
    /// Input DEX file (`v035`–`v041`, including `v041` container DEX).
    input: PathBuf,

    /// Output directory for `.smali` files (default: `out`).
    #[arg(short = 'o', long = "output", default_value = "out")]
    output: PathBuf,

    /// Emit `.locals` directive instead of `.registers`.
    #[arg(short = 'l', long = "use-locals")]
    use_locals: bool,

    /// Use `vN` register names for parameters instead of `pN`.
    #[arg(long = "no-parameter-registers")]
    no_parameter_registers: bool,

    /// Use sequential per-prefix label numbering instead of code-unit addresses.
    #[arg(long = "sequential-labels", visible_alias = "sl")]
    sequential_labels: bool,

    /// Omit debug directives (`.line`, `.local`, `.prologue`, `.source`, etc.).
    #[arg(long = "no-debug-info")]
    no_debug_info: bool,

    /// Emit `#@<hex>` code-unit offset comments before instructions.
    #[arg(long = "code-offsets", visible_alias = "off")]
    code_offsets: bool,

    /// Omit helper comments (`# getter for:`, `# invokes:`, etc.) for synthetic accessors.
    #[arg(long = "no-accessor-comments")]
    no_accessor_comments: bool,

    /// Omit defining class prefix for field/method references inside the same class.
    #[arg(long = "implicit-references", visible_alias = "ir")]
    implicit_references: bool,

    /// Skip Adler-32 checksum and SHA-1 signature header verification.
    #[arg(long = "skip-verify")]
    skip_verify: bool,

    /// Disambiguate colliding class paths case-insensitively (for NTFS/APFS).
    #[arg(long = "case-insensitive-paths")]
    case_insensitive_paths: bool,

    /// Comma-separated class descriptors to disassemble (e.g., `Lcom/example/Foo;`).
    #[arg(long = "classes", value_delimiter = ',')]
    classes: Option<Vec<String>>,

    /// Select a single logical DEX entry index from a `v041` container (default: `0`).
    #[arg(
        long = "dex-index",
        default_value_t = 0,
        conflicts_with = "all_entries"
    )]
    dex_index: usize,

    /// Disassemble all logical DEX entries in a `v041` container into `dex0/`, `dex1/`, ...
    #[arg(long = "all-entries")]
    all_entries: bool,

    /// Number of worker threads to use when emitting `.smali` files (default: CPU count).
    #[arg(short = 'j', long = "jobs", value_parser = clap::value_parser!(usize))]
    jobs: Option<usize>,
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::Decompile {
            target: DecompileTarget::Smali(args),
        } => {
            if args.jobs == Some(0) {
                return Err("--jobs must be at least 1".to_string());
            }
            let jobs = args
                .jobs
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));

            let bytes = fs::read(&args.input)
                .map_err(|e| format!("failed to read '{}': {e}", args.input.display()))?;

            let parse_options = ParseOptions {
                verify_checksum: !args.skip_verify,
                verify_signature: !args.skip_verify,
            };

            let smali_options = SmaliOptions {
                api_level: None,
                parameter_registers: !args.no_parameter_registers,
                use_locals_directive: args.use_locals,
                sequential_labels: args.sequential_labels,
                debug_info: !args.no_debug_info,
                code_offsets: args.code_offsets,
                accessor_comments: !args.no_accessor_comments,
                implicit_references: args.implicit_references,
                case_insensitive_paths: args.case_insensitive_paths,
                modify_windows_reserved: cfg!(windows),
                class_filter: args.classes,
                jobs,
            };

            if args.all_entries {
                let container = DexContainer::parse_with_options(&bytes, &parse_options)
                    .map_err(|e| format!("failed to parse '{}': {e}", args.input.display()))?;
                for module in &container.modules {
                    for warning in &module.warnings {
                        eprintln!(
                            "warning [dex{}]: {}",
                            module.provenance.entry_index, warning.message
                        );
                    }
                }
                emit_container(&container, &args.output, &smali_options)
                    .map_err(|e| format!("failed to emit smali: {e}"))?;
            } else {
                let module = DexContainer::parse_entry(&bytes, args.dex_index, &parse_options)
                    .map_err(|e| format!("failed to parse '{}': {e}", args.input.display()))?;
                for warning in &module.warnings {
                    eprintln!("warning: {}", warning.message);
                }
                emit_module_to_dir(&module, &args.output, &smali_options)
                    .map_err(|e| format!("failed to emit smali: {e}"))?;
            }

            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
