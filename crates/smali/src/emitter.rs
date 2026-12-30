//! Directory emission entry points for single-module and container DEX models.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

use dexutils_dex::error::DexError;
use dexutils_dex::model::{ClassDef, DexContainer, DexModule};

use crate::accessor::SyntheticAccessorResolver;
use crate::class_writer::write_class_with_resolver;
use crate::options::SmaliOptions;
use crate::path::ClassPathMapper;

const PARALLEL_THRESHOLD: usize = 64;

/// Error returned while emitting `.smali` files to disk.
#[derive(Debug)]
pub enum EmitError {
    /// Error encountered while reading or formatting DEX model items.
    Dex(DexError),
    /// Filesystem I/O error while creating directories or writing files.
    Io(std::io::Error),
    /// Invalid class descriptor or output path mapping failure.
    InvalidPath(String),
}

impl fmt::Display for EmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dex(err) => write!(f, "DEX error: {err}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::InvalidPath(msg) => write!(f, "invalid output path: {msg}"),
        }
    }
}

impl std::error::Error for EmitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Dex(err) => Some(err),
            Self::Io(err) => Some(err),
            Self::InvalidPath(_) => None,
        }
    }
}

impl From<DexError> for EmitError {
    fn from(err: DexError) -> Self {
        Self::Dex(err)
    }
}

impl From<std::io::Error> for EmitError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Summary statistics returned after emitting `.smali` files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmitStats {
    /// Total number of class definitions emitted.
    pub classes_written: usize,
    /// Total number of `.smali` files written to disk.
    pub files_written: usize,
}

/// Emits all matching classes in `module` as `.smali` files directly under `output_dir`.
///
/// Classes are sorted lexicographically by descriptor and mapped through
/// [`ClassPathMapper::path_for_class`] on the calling thread before any worker
/// threads start, so collision suffixes and directory creation remain 100%
/// deterministic regardless of `options.jobs`.
pub fn emit_module_to_dir(
    module: &DexModule,
    output_dir: &Path,
    options: &SmaliOptions,
) -> Result<EmitStats, EmitError> {
    fs::create_dir_all(output_dir)?;

    let mut classes: Vec<(String, &ClassDef)> = Vec::with_capacity(module.classes.len());
    for class in &module.classes {
        let desc = module.type_desc(class.type_idx)?.to_string_lossy();
        if let Some(filter) = options.class_filter.as_ref()
            && !filter.is_empty()
            && !filter.iter().any(|allowed| allowed == &desc)
        {
            continue;
        }
        classes.push((desc, class));
    }

    classes.sort_by(|(a, _), (b, _)| a.cmp(b));

    let mut mapper = ClassPathMapper::new(
        options.case_insensitive_paths,
        options.modify_windows_reserved,
    );
    let mut tasks: Vec<(PathBuf, &ClassDef)> = Vec::with_capacity(classes.len());
    let mut dirs: BTreeSet<PathBuf> = BTreeSet::new();
    for (desc, class) in classes {
        let rel_path = mapper
            .path_for_class(&desc)
            .map_err(EmitError::InvalidPath)?;
        let full_path = output_dir.join(rel_path);
        if let Some(parent) = full_path.parent() {
            dirs.insert(parent.to_path_buf());
        }
        tasks.push((full_path, class));
    }

    for dir in dirs {
        fs::create_dir_all(dir)?;
    }

    let resolver = options
        .accessor_comments
        .then(|| SyntheticAccessorResolver::new(module));
    let workers = options.jobs.max(1).min(tasks.len().max(1));

    if workers <= 1 || tasks.len() < PARALLEL_THRESHOLD {
        for (full_path, class) in &tasks {
            let content = write_class_with_resolver(module, class, options, resolver.as_ref())?;
            fs::write(full_path, content)?;
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let first_err: Mutex<Option<EmitError>> = Mutex::new(None);
        let tasks_ref = tasks.as_slice();
        let resolver_ref = resolver.as_ref();

        thread::scope(|scope| {
            for _ in 0..workers {
                let next_idx = &next_idx;
                let failed = &failed;
                let first_err = &first_err;
                scope.spawn(move || {
                    loop {
                        if failed.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        let Some((full_path, class)) = tasks_ref.get(idx) else {
                            break;
                        };
                        let res = write_class_with_resolver(module, class, options, resolver_ref)
                            .map_err(EmitError::from)
                            .and_then(|content| {
                                fs::write(full_path, content).map_err(EmitError::from)
                            });
                        if let Err(err) = res {
                            failed.store(true, Ordering::Relaxed);
                            if let Ok(mut slot) = first_err.lock()
                                && slot.is_none()
                            {
                                *slot = Some(err);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Ok(mut slot) = first_err.lock()
            && let Some(err) = slot.take()
        {
            return Err(err);
        }
    }

    Ok(EmitStats {
        classes_written: tasks.len(),
        files_written: tasks.len(),
    })
}

/// Emits all matching classes in `module` to `output_dir`.
///
/// Equivalent to [`emit_module_to_dir`].
pub fn emit_module(
    module: &DexModule,
    output_dir: &Path,
    options: &SmaliOptions,
) -> Result<EmitStats, EmitError> {
    emit_module_to_dir(module, output_dir, options)
}

/// Emits all logical modules in `container` to `output_dir`.
///
/// When `container.modules.len() == 1`, classes are written directly into `output_dir`.
/// When `container.modules.len() > 1` (such as `v041` multi-DEX containers), each module
/// is written into `output_dir/dex0`, `output_dir/dex1`, and so on.
pub fn emit_container(
    container: &DexContainer,
    output_dir: &Path,
    options: &SmaliOptions,
) -> Result<EmitStats, EmitError> {
    fs::create_dir_all(output_dir)?;

    if container.modules.len() == 1 {
        return emit_module_to_dir(&container.modules[0], output_dir, options);
    }

    let mut total = EmitStats {
        classes_written: 0,
        files_written: 0,
    };
    for (idx, module) in container.modules.iter().enumerate() {
        let subdir = output_dir.join(format!("dex{idx}"));
        let stats = emit_module_to_dir(module, &subdir, options)?;
        total.classes_written += stats.classes_written;
        total.files_written += stats.files_written;
    }

    Ok(total)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    use dexutils_dex::model::DexProvenance;
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::{AccessFlags, ClassIdx, StringIdx, TypeIdx};
    use dexutils_dex::version::DexVersion;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("dexutils_smali_{name}_{nanos}"))
    }

    fn module_with_classes(descriptors: &[&str]) -> DexModule {
        let strings: Vec<Mutf8String> = descriptors
            .iter()
            .map(|d| Mutf8String::from_str_lossy(d))
            .collect();
        let types: Vec<StringIdx> = (0..descriptors.len() as u32).map(StringIdx).collect();
        let classes: Vec<ClassDef> = (0..descriptors.len() as u32)
            .map(|i| ClassDef {
                class_def_idx: ClassIdx(i),
                type_idx: TypeIdx(i),
                access_flags: AccessFlags(AccessFlags::PUBLIC),
                superclass_idx: None,
                interfaces: vec![],
                source_file_idx: None,
                annotations: vec![],
                static_fields: vec![],
                instance_fields: vec![],
                direct_methods: vec![],
                virtual_methods: vec![],
            })
            .collect();
        DexModule {
            provenance: DexProvenance {
                version: DexVersion::V035,
                endian: Endian::Little,
                entry_index: 0,
                header_offset: 0,
                file_size: 112,
                container_size: 112,
                checksum_valid: None,
                signature_valid: None,
                map_item_count: 0,
            },
            strings,
            types,
            protos: vec![],
            fields: vec![],
            methods: vec![],
            call_sites: vec![],
            method_handles: vec![],
            classes,
            has_hiddenapi_section: false,
            warnings: vec![],
        }
    }

    #[test]
    fn emits_single_module_and_respects_filter() {
        let out = temp_dir("single");
        let module = module_with_classes(&["Lb/Two;", "La/One;"]);
        let opts = SmaliOptions {
            class_filter: Some(vec!["La/One;".to_string()]),
            ..SmaliOptions::default()
        };

        let stats = emit_module(&module, &out, &opts).unwrap();
        assert_eq!(
            stats,
            EmitStats {
                classes_written: 1,
                files_written: 1,
            }
        );
        assert!(out.join("a/One.smali").exists());
        assert!(!out.join("b/Two.smali").exists());

        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn emits_multi_module_container_into_dex_subdirs() {
        let out = temp_dir("multi");
        let container = DexContainer {
            modules: vec![
                module_with_classes(&["La/First;"]),
                module_with_classes(&["Lb/Second;"]),
            ],
        };

        let stats = emit_container(&container, &out, &SmaliOptions::default()).unwrap();
        assert_eq!(
            stats,
            EmitStats {
                classes_written: 2,
                files_written: 2,
            }
        );
        assert!(out.join("dex0/a/First.smali").exists());
        assert!(out.join("dex1/b/Second.smali").exists());

        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn deterministic_collision_suffix_order() {
        let out = temp_dir("collision");
        let module = module_with_classes(&["La/foo;", "La/Foo;"]);
        let opts = SmaliOptions {
            case_insensitive_paths: true,
            ..SmaliOptions::default()
        };

        let stats = emit_module_to_dir(&module, &out, &opts).unwrap();
        assert_eq!(stats.classes_written, 2);
        let first = fs::read_to_string(out.join("a/Foo.smali")).unwrap();
        let second = fs::read_to_string(out.join("a/foo.1.smali")).unwrap();
        assert!(first.contains(".class public La/Foo;"));
        assert!(second.contains(".class public La/foo;"));

        let _ = fs::remove_dir_all(&out);
    }

    #[test]
    fn parallel_matches_single_threaded_output() {
        let out_seq = temp_dir("par_seq");
        let out_par = temp_dir("par_mt");
        let descs: Vec<String> = (0..80).map(|i| format!("Lp{}/C{i};", i % 5)).collect();
        let desc_refs: Vec<&str> = descs.iter().map(String::as_str).collect();
        let module = module_with_classes(&desc_refs);

        let seq_opts = SmaliOptions {
            jobs: 1,
            ..SmaliOptions::default()
        };
        let par_opts = SmaliOptions {
            jobs: 4,
            ..SmaliOptions::default()
        };

        let s1 = emit_module_to_dir(&module, &out_seq, &seq_opts).unwrap();
        let s2 = emit_module_to_dir(&module, &out_par, &par_opts).unwrap();
        assert_eq!(s1, s2);
        assert_eq!(s1.classes_written, 80);

        for i in 0..80 {
            let rel = format!("p{}/C{i}.smali", i % 5);
            let a = fs::read_to_string(out_seq.join(&rel)).unwrap();
            let b = fs::read_to_string(out_par.join(&rel)).unwrap();
            assert_eq!(a, b);
        }

        let _ = fs::remove_dir_all(&out_seq);
        let _ = fs::remove_dir_all(&out_par);
    }
}
