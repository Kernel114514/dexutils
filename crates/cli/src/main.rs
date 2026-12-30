//! CLI frontend for `dexutils`.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use dexutils_dex::{DexContainer, ParseOptions};
use dexutils_java::JavaOptions;
use dexutils_java::emitter::{emit_java_container_with_classpath, emit_java_module_with_classpath};
use dexutils_smali::{SmaliOptions, emit_container, emit_module_to_dir};

#[derive(Debug, Parser)]
#[command(
    name = "dexutils",
    version,
    about = "Pure-Rust Android DEX parser, smali disassembler, and Java decompiler"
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
    /// Decompile DEX bytecode into `.java` source files.
    Java(JavaArgs),
}

#[derive(Debug, Args)]
struct JavaArgs {
    /// Input DEX file (`v035`–`v041`, including `v041` container DEX).
    input: PathBuf,

    /// Output directory for `.java` files (default: `out`).
    #[arg(short = 'o', long = "output", default_value = "out")]
    output: PathBuf,

    /// Additional DEX file(s) used to enrich type hierarchy queries.
    #[arg(long = "classpath")]
    classpath: Vec<PathBuf>,

    /// Comma-separated class descriptors or dotted names to decompile.
    #[arg(long = "classes", value_delimiter = ',')]
    classes: Option<Vec<String>>,

    /// Select a single logical DEX entry index from a `v041` container (default: `0`).
    #[arg(
        long = "dex-index",
        default_value_t = 0,
        conflicts_with = "all_entries"
    )]
    dex_index: usize,

    /// Decompile all logical DEX entries in a `v041` container into `dex0/`, `dex1/`, ...
    #[arg(long = "all-entries")]
    all_entries: bool,

    /// Skip Adler-32 checksum and SHA-1 signature header verification.
    #[arg(long = "skip-verify")]
    skip_verify: bool,

    /// Emit synthetic classes, fields, and methods.
    #[arg(long = "show-synthetic")]
    show_synthetic: bool,

    /// Disambiguate colliding class paths case-insensitively.
    #[arg(long = "case-insensitive-paths")]
    case_insensitive_paths: bool,

    /// Omit diagnostic comments from generated Java files.
    #[arg(long = "no-diagnostics")]
    no_diagnostics: bool,

    /// Maximum control-flow region nesting depth before dispatcher fallback.
    #[arg(long = "max-region-depth", default_value_t = 512)]
    max_region_depth: usize,

    /// Number of worker threads to use when emitting `.java` files (default: CPU count).
    #[arg(short = 'j', long = "jobs", value_parser = clap::value_parser!(usize))]
    jobs: Option<usize>,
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
        Command::Decompile {
            target: DecompileTarget::Java(args),
        } => {
            if args.jobs == Some(0) {
                return Err("--jobs must be at least 1".to_string());
            }
            let jobs = args
                .jobs
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));

            let parse_options = ParseOptions {
                verify_checksum: !args.skip_verify,
                verify_signature: !args.skip_verify,
            };

            let mut cp_containers = Vec::with_capacity(args.classpath.len());
            for cp_path in &args.classpath {
                let cp_bytes = fs::read(cp_path).map_err(|e| {
                    format!("failed to read classpath '{}': {e}", cp_path.display())
                })?;
                let cp =
                    DexContainer::parse_with_options(&cp_bytes, &parse_options).map_err(|e| {
                        format!("failed to parse classpath '{}': {e}", cp_path.display())
                    })?;
                cp_containers.push(cp);
            }
            let cp_refs: Vec<_> = cp_containers
                .iter()
                .flat_map(|c| c.modules.iter())
                .collect();

            let bytes = fs::read(&args.input)
                .map_err(|e| format!("failed to read '{}': {e}", args.input.display()))?;

            let java_options = JavaOptions {
                show_synthetic: args.show_synthetic,
                max_region_depth: args.max_region_depth,
                case_insensitive_paths: args.case_insensitive_paths,
                modify_windows_reserved: cfg!(windows),
                class_filter: args.classes,
                jobs,
                emit_diagnostics_comments: !args.no_diagnostics,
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
                emit_java_container_with_classpath(
                    &container,
                    &cp_refs,
                    &args.output,
                    &java_options,
                )
                .map_err(|e| format!("failed to emit java: {e}"))?;
            } else {
                let module = DexContainer::parse_entry(&bytes, args.dex_index, &parse_options)
                    .map_err(|e| format!("failed to parse '{}': {e}", args.input.display()))?;
                for warning in &module.warnings {
                    eprintln!("warning: {}", warning.message);
                }
                emit_java_module_with_classpath(&module, &cp_refs, &args.output, &java_options)
                    .map_err(|e| format!("failed to emit java: {e}"))?;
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
