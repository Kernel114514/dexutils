//! Single-pass module orchestrator converting parsed DEX models into `.java` files.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

use dexutils_dex::annotations::{AnnotationItem, AnnotationVisibility};
use dexutils_dex::encoded_value::EncodedValue;
use dexutils_dex::model::{ClassDef, DexContainer, DexModule, MethodDef};
use dexutils_dex::types::{AccessFlags, ClassIdx, MethodIdx};
use dexutils_ir::cfg::build_cfg;
use dexutils_ir::debug_apply::apply_debug_hints;
use dexutils_ir::dom::compute_dom_info;
use dexutils_ir::lift::lift_method_body;
use dexutils_ir::signature::{
    ClassSignature, FieldSignature, MethodSignature, TypeParam, extract_signature_string,
    parse_class_signature, parse_field_signature, parse_method_signature,
};
use dexutils_ir::ssa::build_ssa;
use dexutils_ir::{
    Cfg, CompilerProvenance, DiagnosticSink, DomInfo, TypeHierarchy, TypedSsaFunc, infer_types,
};
use dexutils_resugar::{NestBridgeKind, ResugarResult, run_resugar_pipeline};

use crate::ast::{
    JavaAnnotation, JavaClass, JavaExpr, JavaField, JavaMethod, JavaModifiers, JavaParam, JavaStmt,
    JavaType, JavaUnit, LambdaBody, Literal, MethodKind, TypeKind,
};
use crate::control_flow::cleanup_control_flow;
use crate::expr_fold::ssa_var_name;
use crate::finally::recover_finally;
use crate::imports::build_imports;
use crate::options::JavaOptions;
use crate::path::ClassPathMapper;
use crate::print::print_unit;
use crate::structure::structure_method;
use crate::synchronized::recover_synchronized;
use crate::twr::recover_twr;

const ENCLOSING_CLASS_DESC: &str = "Ldalvik/annotation/EnclosingClass;";
const INNER_CLASS_DESC: &str = "Ldalvik/annotation/InnerClass;";
const SIGNATURE_DESC: &str = "Ldalvik/annotation/Signature;";
const THROWS_DESC: &str = "Ldalvik/annotation/Throws;";
const METHOD_PARAMETERS_DESC: &str = "Ldalvik/annotation/MethodParameters;";
const OBJECT_DESC: &str = "Ljava/lang/Object;";
const ENUM_DESC: &str = "Ljava/lang/Enum;";
const RECORD_DESC: &str = "Ljava/lang/Record;";

/// Errors returned while emitting Java source files.
#[derive(Debug)]
pub enum EmitError {
    /// Filesystem I/O failure.
    Io(io::Error),
    /// Invalid or colliding output class path.
    InvalidPath(String),
    /// Internal pipeline error.
    Internal(String),
}

impl fmt::Display for EmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::InvalidPath(msg) => write!(f, "invalid output path: {msg}"),
            Self::Internal(msg) => write!(f, "emission error: {msg}"),
        }
    }
}

impl std::error::Error for EmitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidPath(_) | Self::Internal(_) => None,
        }
    }
}

impl From<io::Error> for EmitError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Summary metrics produced by Java emission.
#[derive(Debug, Clone, Default)]
pub struct EmitStats {
    /// Number of top-level `.java` compilation units written.
    pub classes_emitted: usize,
    /// Number of proven-synthetic classes omitted because `show_synthetic` is `false`.
    pub classes_skipped_synthetic: usize,
    /// Total number of methods emitted (including constructors and static initializers).
    pub methods_emitted: usize,
    /// Number of methods that used the switch-dispatcher CFG fallback.
    pub dispatcher_fallbacks: usize,
    /// Aggregated diagnostics produced across the pipeline.
    pub diagnostics: DiagnosticSink,
}

/// Precomputed per-method IR artifacts for a module.
struct MethodIr {
    cfg: Cfg,
    dom: DomInfo,
    typed: TypedSsaFunc,
}

/// Shared read-only context used while converting a module into [`JavaUnit`]s.
struct EmitCtx<'a> {
    module: &'a DexModule,
    hierarchy: &'a TypeHierarchy,
    doms: &'a BTreeMap<MethodIdx, DomInfo>,
    cfgs: &'a BTreeMap<MethodIdx, Cfg>,
    typed_methods: &'a BTreeMap<MethodIdx, TypedSsaFunc>,
    resugar: &'a ResugarResult,
    options: &'a JavaOptions,
    classes_by_idx: BTreeMap<ClassIdx, &'a ClassDef>,
    classes_by_desc: BTreeMap<String, &'a ClassDef>,
    methods_by_idx: BTreeMap<MethodIdx, (&'a ClassDef, &'a MethodDef)>,
    inner_children: BTreeMap<ClassIdx, Vec<ClassIdx>>,
    nested_names: BTreeMap<String, String>,
    literal_dollar_descs: BTreeSet<String>,
    default_package: Option<String>,
    nest_bridges_by_sig: BTreeMap<(String, String, usize), NestBridgeKind>,
    companion_to_iface: BTreeMap<String, String>,
}

/// Emits Java source files for every matching class in `module` into `out_dir`.
pub fn emit_java_module(
    module: &DexModule,
    out_dir: &Path,
    options: &JavaOptions,
) -> Result<EmitStats, EmitError> {
    emit_java_module_with_classpath(module, &[], out_dir, options)
}

/// Emits Java source files for `module`, enriching type hierarchy queries with `classpath`.
pub fn emit_java_module_with_classpath(
    module: &DexModule,
    classpath: &[&DexModule],
    out_dir: &Path,
    options: &JavaOptions,
) -> Result<EmitStats, EmitError> {
    let mut stats = EmitStats::default();
    let provenance = CompilerProvenance::from_module(module);
    let mut hierarchy = TypeHierarchy::from_module(module);
    for cp in classpath {
        hierarchy.add_module(cp);
    }

    let mut cfgs: BTreeMap<MethodIdx, Cfg> = BTreeMap::new();
    let mut doms: BTreeMap<MethodIdx, DomInfo> = BTreeMap::new();
    let mut typed_methods: BTreeMap<MethodIdx, TypedSsaFunc> = BTreeMap::new();
    let mut classes_by_idx: BTreeMap<ClassIdx, &ClassDef> = BTreeMap::new();
    let mut classes_by_desc: BTreeMap<String, &ClassDef> = BTreeMap::new();
    let mut methods_by_idx: BTreeMap<MethodIdx, (&ClassDef, &MethodDef)> = BTreeMap::new();

    for class in &module.classes {
        classes_by_idx.insert(class.class_def_idx, class);
        if let Ok(desc) = module.type_desc(class.type_idx) {
            classes_by_desc.insert(desc.to_string_lossy(), class);
        }
        for method in class.direct_methods.iter().chain(&class.virtual_methods) {
            methods_by_idx.insert(method.method_idx, (class, method));
            if let Some(ir) = analyze_method(module, &hierarchy, method, &mut stats.diagnostics) {
                cfgs.insert(method.method_idx, ir.cfg);
                doms.insert(method.method_idx, ir.dom);
                typed_methods.insert(method.method_idx, ir.typed);
            }
        }
    }

    let resugar = run_resugar_pipeline(module, &provenance, &hierarchy, &cfgs, &typed_methods);
    stats.diagnostics.extend(resugar.state.diagnostics.clone());

    let (nested_set, inner_children) = compute_nesting(module, &classes_by_desc, &resugar, options);
    let nested_names = compute_nested_names(module, &classes_by_idx, &nested_set, &inner_children);
    let literal_dollar_descs: BTreeSet<String> = module
        .classes
        .iter()
        .filter(|c| !nested_set.contains(&c.class_def_idx))
        .filter_map(|c| {
            let desc = module.type_desc(c.type_idx).ok()?.to_string_lossy();
            desc.contains('$').then_some(desc)
        })
        .collect();
    let nest_bridges_by_sig =
        build_nest_bridge_map(module, &resugar, &inner_children, &classes_by_desc);
    let companion_to_iface = build_companion_map(module, &classes_by_idx, &resugar);

    let default_package = choose_default_package(module);
    let ctx = EmitCtx {
        module,
        hierarchy: &hierarchy,
        doms: &doms,
        cfgs: &cfgs,
        typed_methods: &typed_methods,
        resugar: &resugar,
        options,
        classes_by_idx,
        classes_by_desc,
        methods_by_idx,
        inner_children,
        nested_names,
        literal_dollar_descs,
        default_package,
        nest_bridges_by_sig,
        companion_to_iface,
    };

    let inlined_enum_subclasses: BTreeSet<String> = module
        .classes
        .iter()
        .filter_map(|c| {
            let sup = c.superclass_idx?;
            let sup_desc = module.type_desc(sup).ok()?.to_string_lossy();
            let sup_cls = ctx.classes_by_desc.get(&sup_desc)?;
            if !sup_cls.access_flags.contains(AccessFlags::ENUM) {
                return None;
            }
            let desc = module.type_desc(c.type_idx).ok()?.to_string_lossy();
            Some(desc)
        })
        .collect();

    // Collect and deterministically sort top-level classes to emit.
    let mut top_level_entries: Vec<(String, ClassIdx)> = Vec::new();
    for class in &module.classes {
        if nested_set.contains(&class.class_def_idx) {
            continue;
        }
        if !options.show_synthetic
            && resugar.is_hidden_class(class.class_def_idx)
            && resugar.lambda_for_class(class.class_def_idx).is_none()
        {
            stats.classes_skipped_synthetic += 1;
            continue;
        }
        let Ok(desc_m) = module.type_desc(class.type_idx) else {
            continue;
        };
        let desc = desc_m.to_string_lossy();
        if !options.show_synthetic && inlined_enum_subclasses.contains(&desc) {
            stats.classes_skipped_synthetic += 1;
            continue;
        }
        if !matches_class_filter(&desc, options.class_filter.as_deref()) {
            continue;
        }
        top_level_entries.push((desc, class.class_def_idx));
    }
    top_level_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut mapper = ClassPathMapper::new(
        options.case_insensitive_paths,
        options.modify_windows_reserved,
    );
    let mut planned: Vec<(std::path::PathBuf, ClassIdx)> =
        Vec::with_capacity(top_level_entries.len());
    let mut unique_dirs: BTreeSet<std::path::PathBuf> = BTreeSet::new();

    for (desc, class_idx) in top_level_entries {
        let path_desc = if let Some(dp) = &ctx.default_package
            && let Some(inner) = desc.strip_prefix('L').and_then(|s| s.strip_suffix(';'))
            && !inner.contains('/')
        {
            format!("L{dp}/{inner};")
        } else {
            desc
        };
        let rel = mapper
            .path_for_class(&path_desc)
            .map_err(EmitError::InvalidPath)?;
        let full = out_dir.join(rel);
        if let Some(parent) = full.parent() {
            unique_dirs.insert(parent.to_path_buf());
        }
        planned.push((full, class_idx));
    }

    fs::create_dir_all(out_dir)?;
    for dir in &unique_dirs {
        fs::create_dir_all(dir)?;
    }

    let jobs = options.jobs.max(1);
    if jobs <= 1 || planned.len() <= 1 {
        for (out_path, class_idx) in planned {
            let Some(&class_def) = ctx.classes_by_idx.get(&class_idx) else {
                continue;
            };
            let mut unit = build_unit(&ctx, class_def, &mut stats);
            build_imports(&mut unit);
            let text = print_unit(&unit);
            fs::write(out_path, text)?;
            stats.classes_emitted += 1;
        }
        return Ok(stats);
    }

    use std::sync::atomic::{AtomicUsize, Ordering};
    let worker_count = jobs.min(planned.len());
    let next_idx = AtomicUsize::new(0);
    let ctx_ref = &ctx;
    let planned_ref = &planned;
    let next_ref = &next_idx;

    let worker_results: Vec<Result<EmitStats, EmitError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..worker_count)
            .map(|_| {
                scope.spawn(move || -> Result<EmitStats, EmitError> {
                    let mut local_stats = EmitStats::default();
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        let Some((out_path, class_idx)) = planned_ref.get(idx) else {
                            break;
                        };
                        let Some(&class_def) = ctx_ref.classes_by_idx.get(class_idx) else {
                            continue;
                        };
                        let mut unit = build_unit(ctx_ref, class_def, &mut local_stats);
                        build_imports(&mut unit);
                        let text = print_unit(&unit);
                        fs::write(out_path, text)?;
                        local_stats.classes_emitted += 1;
                    }
                    Ok(local_stats)
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(EmitError::Internal("worker thread panicked".to_string()))
                })
            })
            .collect()
    });

    for res in worker_results {
        let sub = res?;
        stats.classes_emitted += sub.classes_emitted;
        stats.methods_emitted += sub.methods_emitted;
        stats.dispatcher_fallbacks += sub.dispatcher_fallbacks;
        stats.diagnostics.extend(sub.diagnostics);
    }

    Ok(stats)
}

/// Emits Java source files for every logical DEX entry in `container`.
///
/// Single-entry containers write directly into `out_dir`; multi-entry containers
/// write into `dex0/`, `dex1/`, and so on.
pub fn emit_java_container(
    container: &DexContainer,
    out_dir: &Path,
    options: &JavaOptions,
) -> Result<EmitStats, EmitError> {
    emit_java_container_with_classpath(container, &[], out_dir, options)
}

/// Emits Java source files for every logical DEX entry in `container`, with extra `classpath` modules.
pub fn emit_java_container_with_classpath(
    container: &DexContainer,
    classpath: &[&DexModule],
    out_dir: &Path,
    options: &JavaOptions,
) -> Result<EmitStats, EmitError> {
    let mut total = EmitStats::default();
    if container.modules.len() == 1 {
        if let Some(module) = container.modules.first() {
            return emit_java_module_with_classpath(module, classpath, out_dir, options);
        }
        return Ok(total);
    }
    for (idx, module) in container.modules.iter().enumerate() {
        let mut all_cp: Vec<&DexModule> =
            Vec::with_capacity(classpath.len() + container.modules.len());
        for other in &container.modules {
            if other.provenance.entry_index != module.provenance.entry_index {
                all_cp.push(other);
            }
        }
        all_cp.extend_from_slice(classpath);
        let sub_dir = out_dir.join(format!("dex{idx}"));
        let sub = emit_java_module_with_classpath(module, &all_cp, &sub_dir, options)?;
        total.classes_emitted += sub.classes_emitted;
        total.classes_skipped_synthetic += sub.classes_skipped_synthetic;
        total.methods_emitted += sub.methods_emitted;
        total.dispatcher_fallbacks += sub.dispatcher_fallbacks;
        total.diagnostics.extend(sub.diagnostics);
    }
    Ok(total)
}

fn analyze_method(
    module: &DexModule,
    hierarchy: &TypeHierarchy,
    method: &MethodDef,
    diagnostics: &mut DiagnosticSink,
) -> Option<MethodIr> {
    let body = method.body.as_ref()?;
    let method_ref = module.method(method.method_idx).ok()?;
    let class_type = method_ref.class_idx;
    let method_sig = parse_method_sig(module, &method.annotations);

    let tac = match lift_method_body(body) {
        Ok(t) => t,
        Err(err) => {
            diagnostics.warn("lift", None, format!("failed to lift method body: {err}"));
            return None;
        }
    };
    let cfg = build_cfg(tac);
    let dom = compute_dom_info(&cfg);
    let ssa = build_ssa(&cfg, &dom, module, class_type, method);
    let mut typed = infer_types(
        ssa,
        module,
        hierarchy,
        class_type,
        method,
        method_sig.as_ref(),
    );
    apply_debug_hints(&mut typed, body, module);
    Some(MethodIr { cfg, dom, typed })
}

fn compute_nesting(
    module: &DexModule,
    classes_by_desc: &BTreeMap<String, &ClassDef>,
    resugar: &ResugarResult,
    options: &JavaOptions,
) -> (BTreeSet<ClassIdx>, BTreeMap<ClassIdx, Vec<ClassIdx>>) {
    let mut parent_of: BTreeMap<ClassIdx, ClassIdx> = BTreeMap::new();
    for class in &module.classes {
        if !options.show_synthetic && resugar.is_hidden_class(class.class_def_idx) {
            continue;
        }
        let Some(enclosing_desc) = extract_enclosing_class(module, &class.annotations) else {
            continue;
        };
        let Some((_, inner_name)) = extract_inner_class_info(module, &class.annotations) else {
            continue;
        };
        let Some(name) = inner_name else {
            continue;
        };
        if name.is_empty() || !is_simple_ident(&name) {
            continue;
        }
        let Some(&enclosing_class) = classes_by_desc.get(&enclosing_desc) else {
            continue;
        };
        if enclosing_class.class_def_idx == class.class_def_idx {
            continue;
        }
        if !options.show_synthetic && resugar.is_hidden_class(enclosing_class.class_def_idx) {
            continue;
        }
        parent_of.insert(class.class_def_idx, enclosing_class.class_def_idx);
    }

    // Break any hypothetical cycles deterministically.
    let mut safe_parent: BTreeMap<ClassIdx, ClassIdx> = BTreeMap::new();
    for (&child, &parent) in &parent_of {
        let mut seen = BTreeSet::new();
        seen.insert(child);
        let mut cur = parent;
        let mut cycle = false;
        while let Some(&next) = parent_of.get(&cur) {
            if !seen.insert(cur) {
                cycle = true;
                break;
            }
            cur = next;
        }
        if !cycle {
            safe_parent.insert(child, parent);
        }
    }

    let mut nested = BTreeSet::new();
    let mut children: BTreeMap<ClassIdx, Vec<ClassIdx>> = BTreeMap::new();
    for (&child, &parent) in &safe_parent {
        nested.insert(child);
        children.entry(parent).or_default().push(child);
    }
    for list in children.values_mut() {
        list.sort_by_key(|idx| idx.0);
    }
    (nested, children)
}

fn choose_default_package(module: &DexModule) -> Option<String> {
    let mut has_default = false;
    let mut named_pkgs: BTreeSet<String> = BTreeSet::new();
    for class in &module.classes {
        let Ok(desc_m) = module.type_desc(class.type_idx) else {
            continue;
        };
        let desc = desc_m.to_string_lossy();
        let Some(inner) = desc.strip_prefix('L').and_then(|s| s.strip_suffix(';')) else {
            continue;
        };
        if let Some(slash) = inner.rfind('/') {
            named_pkgs.insert(inner[..slash].replace('/', "."));
        } else {
            has_default = true;
        }
    }
    if !has_default || named_pkgs.is_empty() {
        return None;
    }
    if !named_pkgs.contains("defpackage") {
        return Some("defpackage".to_string());
    }
    for i in 1u32.. {
        let candidate = format!("defpackage_{i}");
        if !named_pkgs.contains(&candidate) {
            return Some(candidate);
        }
    }
    Some("defpackage".to_string())
}

fn build_unit(ctx: &EmitCtx<'_>, class_def: &ClassDef, stats: &mut EmitStats) -> JavaUnit {
    let desc = ctx
        .module
        .type_desc(class_def.type_idx)
        .map(|s| s.to_string_lossy())
        .unwrap_or_else(|_| "LInvalid;".to_string());
    let ty = JavaType::from_descriptor(&desc);
    let package = ty.package_name().or_else(|| ctx.default_package.clone());
    let mut unit_diag = DiagnosticSink::default();

    let mut top_level = build_class(ctx, class_def, None, stats, &mut unit_diag);
    if ctx.options.emit_diagnostics_comments && ctx.resugar.has_r8_evidence(class_def.class_def_idx)
    {
        top_level.comments.push(
            "NOTE: R8 evidence detected on this class or its related classes; lossy optimizations are not heuristically reversed."
                .to_string(),
        );
    }

    JavaUnit {
        package,
        imports: crate::ast::ImportSet {
            nested_names: ctx.nested_names.clone(),
            literal_dollar_descs: ctx.literal_dollar_descs.clone(),
            default_package: ctx.default_package.clone(),
            ..Default::default()
        },
        top_level,
        diagnostics: unit_diag,
    }
}

fn build_class(
    ctx: &EmitCtx<'_>,
    class_def: &ClassDef,
    nested_name: Option<String>,
    stats: &mut EmitStats,
    unit_diag: &mut DiagnosticSink,
) -> JavaClass {
    let desc = ctx
        .module
        .type_desc(class_def.type_idx)
        .map(|s| s.to_string_lossy())
        .unwrap_or_else(|_| "LInvalid;".to_string());

    let inner_info = extract_inner_class_info(ctx.module, &class_def.annotations);
    let flags = class_def.access_flags;
    let effective_flags = match inner_info {
        Some((inner_flags, _)) if nested_name.is_some() => AccessFlags(inner_flags),
        _ => flags,
    };

    let record_witness = ctx.resugar.record_for_class(class_def.class_def_idx);
    let super_desc = class_def
        .superclass_idx
        .and_then(|idx| ctx.module.type_desc(idx).ok().map(|s| s.to_string_lossy()));

    let kind = if record_witness.is_some() || super_desc.as_deref() == Some(RECORD_DESC) {
        TypeKind::Record
    } else if flags.contains(AccessFlags::ANNOTATION) {
        TypeKind::Annotation
    } else if flags.is_interface() {
        TypeKind::Interface
    } else if flags.contains(AccessFlags::ENUM) && super_desc.as_deref() == Some(ENUM_DESC) {
        TypeKind::Enum
    } else {
        TypeKind::Class
    };

    let mut modifiers = modifiers_from_class_flags(effective_flags, &kind, nested_name.is_some());
    if kind == TypeKind::Enum || kind == TypeKind::Interface || kind == TypeKind::Annotation {
        modifiers.is_static = false;
    } else if nested_name.is_some()
        && kind == TypeKind::Class
        && class_def.instance_fields.iter().any(|f| {
            f.access_flags
                .contains(AccessFlags::FINAL | AccessFlags::SYNTHETIC)
                && ctx
                    .module
                    .field(f.field_idx)
                    .ok()
                    .and_then(|fr| ctx.module.string(fr.name_idx).ok())
                    .is_some_and(|n| n.to_string_lossy() == "this$0")
        })
    {
        modifiers.is_static = true;
    }

    let simple_name = nested_name.unwrap_or_else(|| {
        let base = JavaType::from_descriptor(&desc).simple_name().to_string();
        sanitize_type_name(&base)
    });

    let class_sig = parse_class_sig(ctx.module, &class_def.annotations);
    let type_params = class_sig
        .as_ref()
        .map(|s| s.type_params.iter().map(format_type_param).collect())
        .unwrap_or_default();

    let superclass = match &kind {
        TypeKind::Interface | TypeKind::Annotation | TypeKind::Enum | TypeKind::Record => None,
        TypeKind::Class => {
            if let Some(sig) = &class_sig {
                let st = JavaType::from_generic_type(&sig.superclass);
                if matches!(&st, JavaType::Class { descriptor, .. } if descriptor == OBJECT_DESC) {
                    None
                } else {
                    Some(st)
                }
            } else {
                super_desc
                    .filter(|s| s != OBJECT_DESC)
                    .map(|s| JavaType::from_descriptor(&s))
            }
        }
    };

    let interfaces: Vec<JavaType> = if let Some(sig) = &class_sig {
        sig.interfaces
            .iter()
            .map(JavaType::from_generic_type)
            .filter(|t| {
                !(kind == TypeKind::Annotation
                    && matches!(t, JavaType::Class { descriptor, .. } if descriptor == "Ljava/lang/annotation/Annotation;"))
            })
            .collect()
    } else {
        class_def
            .interfaces
            .iter()
            .filter_map(|&idx| ctx.module.type_desc(idx).ok().map(|s| s.to_string_lossy()))
            .filter(|d| !(kind == TypeKind::Annotation && d == "Ljava/lang/annotation/Annotation;"))
            .map(|d| JavaType::from_descriptor(&d))
            .collect()
    };

    let annotations = convert_annotations(ctx.module, &class_def.annotations);

    let mut enum_constants = Vec::new();
    let mut record_components = Vec::new();
    let mut fields = Vec::new();

    if let Some(rw) = record_witness {
        for &(field_idx, _accessor_idx) in &rw.components {
            if let Ok(fref) = ctx.module.field(field_idx) {
                let fdesc = ctx
                    .module
                    .type_desc(fref.type_idx)
                    .map(|s| s.to_string_lossy())
                    .unwrap_or_else(|_| OBJECT_DESC.to_string());
                let fname = ctx
                    .module
                    .string(fref.name_idx)
                    .map(|s| s.to_string_lossy())
                    .unwrap_or_else(|_| "field".to_string());
                record_components.push((JavaType::from_descriptor(&fdesc), fname));
            }
        }
    }

    for fdef in class_def
        .static_fields
        .iter()
        .chain(&class_def.instance_fields)
    {
        if !ctx.options.show_synthetic && ctx.resugar.is_hidden_field(fdef.field_idx) {
            continue;
        }
        let Ok(fref) = ctx.module.field(fdef.field_idx) else {
            continue;
        };
        let fname = ctx
            .module
            .string(fref.name_idx)
            .map(|s| s.to_string_lossy())
            .unwrap_or_else(|_| "field".to_string());

        if kind == TypeKind::Enum && fdef.access_flags.contains(AccessFlags::ENUM) {
            enum_constants.push((fname, Vec::new()));
            continue;
        }
        if kind == TypeKind::Enum
            && fname == "$VALUES"
            && fdef.access_flags.contains(AccessFlags::SYNTHETIC)
        {
            continue;
        }
        if kind == TypeKind::Record
            && !fdef.access_flags.is_static()
            && record_components.iter().any(|(_, n)| n == &fname)
        {
            continue;
        }

        let field_sig = parse_field_sig(ctx.module, &fdef.annotations);
        let fty = match field_sig {
            Some(FieldSignature { field_type }) => JavaType::from_generic_type(&field_type),
            None => {
                let fdesc = ctx
                    .module
                    .type_desc(fref.type_idx)
                    .map(|s| s.to_string_lossy())
                    .unwrap_or_else(|_| OBJECT_DESC.to_string());
                JavaType::from_descriptor(&fdesc)
            }
        };

        let mut init = if fdef.access_flags.is_static() {
            fdef.initial_value
                .as_ref()
                .and_then(|v| encoded_value_to_expr(ctx.module, v, &fty))
        } else {
            None
        };
        if init.is_none()
            && fdef.access_flags.is_static()
            && fdef
                .access_flags
                .contains(AccessFlags::FINAL | AccessFlags::SYNTHETIC)
            && fname == "$assertionsDisabled"
            && fty == JavaType::Boolean
        {
            init = Some(JavaExpr::Unary {
                op: crate::ast::UnaryOp::LogNot,
                expr: Box::new(JavaExpr::Invoke {
                    receiver: Some(Box::new(JavaExpr::Lit(Literal::Class(
                        JavaType::from_descriptor(&desc),
                    )))),
                    owner: None,
                    name: "desiredAssertionStatus".to_string(),
                    args: Vec::new(),
                    is_super: false,
                }),
            });
        }

        fields.push(JavaField {
            modifiers: modifiers_from_field_flags(fdef.access_flags, &kind),
            annotations: convert_annotations(ctx.module, &fdef.annotations),
            ty: fty,
            name: sanitize_ident(&fname),
            init,
        });
    }

    let all_methods: Vec<&MethodDef> = class_def
        .direct_methods
        .iter()
        .chain(&class_def.virtual_methods)
        .collect();
    let non_bridge_sigs: BTreeSet<(String, usize)> = all_methods
        .iter()
        .filter(|m| {
            !m.access_flags
                .contains(AccessFlags::BRIDGE | AccessFlags::SYNTHETIC)
        })
        .filter_map(|m| {
            let mref = ctx.module.method(m.method_idx).ok()?;
            let name = ctx.module.string(mref.name_idx).ok()?.to_string_lossy();
            let proto = ctx.module.proto(mref.proto_idx).ok()?;
            Some((name, proto.parameters.len()))
        })
        .collect();

    let mut methods = Vec::new();
    for mdef in all_methods {
        if !ctx.options.show_synthetic
            && (ctx.resugar.staticized(mdef.method_idx).is_some()
                || (ctx.resugar.nest_bridge(mdef.method_idx).is_some()
                    && ctx.module.method(mdef.method_idx).ok().is_some_and(|mr| {
                        let Ok(o) = ctx.module.type_desc(mr.class_idx) else {
                            return false;
                        };
                        let Ok(n) = ctx.module.string(mr.name_idx) else {
                            return false;
                        };
                        let Ok(p) = ctx.module.proto(mr.proto_idx) else {
                            return false;
                        };
                        ctx.nest_bridges_by_sig.contains_key(&(
                            o.to_string_lossy(),
                            n.to_string_lossy(),
                            p.parameters.len(),
                        ))
                    })))
        {
            continue;
        }
        if let Ok(mref) = ctx.module.method(mdef.method_idx)
            && let (Ok(name_m), Ok(proto)) = (
                ctx.module.string(mref.name_idx),
                ctx.module.proto(mref.proto_idx),
            )
        {
            let mname = name_m.to_string_lossy();
            if !ctx.options.show_synthetic
                && mdef
                    .access_flags
                    .contains(AccessFlags::BRIDGE | AccessFlags::SYNTHETIC)
                && non_bridge_sigs.contains(&(mname.clone(), proto.parameters.len()))
            {
                continue;
            }
            if kind == TypeKind::Enum
                && ((mname == "values" && proto.parameters.is_empty())
                    || (mname == "valueOf" && proto.parameters.len() == 1)
                    || mname == "$values"
                    || mname == "<clinit>")
            {
                continue;
            }
        }
        if let Some(jm) = build_method(
            ctx,
            class_def,
            &desc,
            &simple_name,
            &kind,
            mdef,
            false,
            stats,
            unit_diag,
        ) {
            methods.push(jm);
            stats.methods_emitted += 1;
        }
    }

    // Reattach proven interface companion methods back onto their owning interface.
    if let Some(reattached) = ctx
        .resugar
        .state
        .reattached_interface_methods
        .get(&class_def.class_def_idx)
    {
        for &m_idx in reattached {
            if let Some((_, mdef)) = ctx.methods_by_idx.get(&m_idx)
                && let Some(mut jm) = build_method(
                    ctx,
                    class_def,
                    &desc,
                    &simple_name,
                    &kind,
                    mdef,
                    true,
                    stats,
                    unit_diag,
                )
            {
                if let Some(rest) = jm.name.strip_prefix("$default$") {
                    jm.name = rest.to_string();
                    jm.modifiers.is_static = false;
                    jm.modifiers.is_default = true;
                    let param_count = jm.params.len();
                    let matching_indices: Vec<usize> = methods
                        .iter()
                        .enumerate()
                        .filter(|(_, existing)| {
                            existing.body.is_none()
                                && existing.name == jm.name
                                && existing.params.len() == param_count
                        })
                        .map(|(i, _)| i)
                        .collect();
                    if matching_indices.len() == 1
                        && let Some(existing) = methods.get(matching_indices[0])
                    {
                        if jm.type_params.is_empty() && !existing.type_params.is_empty() {
                            jm.type_params = existing.type_params.clone();
                        }
                        if !matches!(existing.return_type, JavaType::Void) {
                            jm.return_type = existing.return_type.clone();
                        }
                        for (dst, src) in jm.params.iter_mut().zip(existing.params.iter()) {
                            dst.ty = src.ty.clone();
                        }
                        if jm.throws.is_empty() && !existing.throws.is_empty() {
                            jm.throws = existing.throws.clone();
                        }
                    }
                    methods.retain(|existing| {
                        !(existing.body.is_none()
                            && existing.name == jm.name
                            && existing.params.len() == param_count)
                    });
                } else if let Some(rest) = jm.name.strip_prefix("$private$") {
                    jm.name = rest.to_string();
                    jm.modifiers.visibility = Some("private");
                    jm.modifiers.is_static = false;
                }
                methods.push(jm);
                stats.methods_emitted += 1;
            }
        }
    }

    if kind == TypeKind::Record && !record_components.is_empty() {
        for m in &mut methods {
            if m.kind != MethodKind::Constructor || m.params.len() != record_components.len() {
                continue;
            }
            let types_match = m
                .params
                .iter()
                .zip(record_components.iter())
                .all(|(p, (cty, _))| p.ty == *cty);
            if !types_match {
                continue;
            }
            let mut renames: Vec<(String, String)> = Vec::new();
            for (p, (_, cname)) in m.params.iter_mut().zip(record_components.iter()) {
                let sanitized = sanitize_ident(cname);
                if p.name != sanitized {
                    renames.push((p.name.clone(), sanitized.clone()));
                    p.name = sanitized;
                }
            }
            if !renames.is_empty()
                && let Some(body) = &mut m.body
            {
                for stmt in body.iter_mut() {
                    visit_stmt_exprs_mut(stmt, &mut |expr| {
                        if let JavaExpr::Local(n) = expr
                            && let Some((_, new_n)) = renames.iter().find(|(old, _)| old == n)
                        {
                            *n = new_n.clone();
                        }
                    });
                }
            }
        }
    }

    if kind == TypeKind::Class && interfaces.len() == 1 {
        let iface_desc = match &interfaces[0] {
            JavaType::Class { descriptor, .. } => Some(descriptor.as_str()),
            _ => None,
        };
        if let Some(idesc) = iface_desc {
            methods.retain(|m| !is_redundant_interface_default_trampoline(m, idesc));
        }
    }

    let mut enum_constant_bodies: BTreeMap<String, Vec<JavaMethod>> = BTreeMap::new();
    if kind == TypeKind::Enum && !enum_constants.is_empty() {
        let sub_descs = sort_enum_constants(
            ctx.module,
            ctx.typed_methods,
            &ctx.classes_by_desc,
            class_def,
            &mut enum_constants,
        );
        for (const_name, sub_desc) in sub_descs {
            if let Some(&sub_cdef) = ctx.classes_by_desc.get(&sub_desc) {
                let mut sub_methods = Vec::new();
                for sm in sub_cdef
                    .direct_methods
                    .iter()
                    .chain(sub_cdef.virtual_methods.iter())
                {
                    let Ok(mr) = ctx.module.method(sm.method_idx) else {
                        continue;
                    };
                    let Ok(sn) = ctx.module.string(mr.name_idx) else {
                        continue;
                    };
                    let sname = sn.to_string_lossy();
                    if sname == "<init>" || sname == "<clinit>" {
                        continue;
                    }
                    if let Some(jm) = build_method(
                        ctx,
                        sub_cdef,
                        &sub_desc,
                        &const_name,
                        &TypeKind::Class,
                        sm,
                        false,
                        stats,
                        unit_diag,
                    ) {
                        sub_methods.push(jm);
                        stats.methods_emitted += 1;
                    }
                }
                if !sub_methods.is_empty() {
                    enum_constant_bodies.insert(const_name, sub_methods);
                }
            }
        }
    }

    let mut need_rethrow_helper = false;
    if kind != TypeKind::Interface {
        let mut idx = 0usize;
        while idx < methods.len() {
            let declares_throwable = methods[idx].throws.iter().any(|t| {
                matches!(t, JavaType::Class { descriptor, .. } if descriptor == "Ljava/lang/Throwable;")
            });
            if !declares_throwable
                && let Some(body) = &mut methods[idx].body
                && rewrite_dispatcher_throwable_rethrows(body)
            {
                need_rethrow_helper = true;
            }
            idx += 1;
        }
        if need_rethrow_helper {
            methods.push(build_rethrow_helper());
        }
    }

    let mut inner_classes = Vec::new();
    if let Some(child_ids) = ctx.inner_children.get(&class_def.class_def_idx) {
        for &child_idx in child_ids {
            if let Some(&child_def) = ctx.classes_by_idx.get(&child_idx) {
                let child_name = extract_inner_class_info(ctx.module, &child_def.annotations)
                    .and_then(|(_, n)| n)
                    .unwrap_or_else(|| "Inner".to_string());
                inner_classes.push(build_class(
                    ctx,
                    child_def,
                    Some(sanitize_type_name(&child_name)),
                    stats,
                    unit_diag,
                ));
            }
        }
    }

    let mut comments = Vec::new();
    if ctx.options.emit_diagnostics_comments
        && ctx
            .resugar
            .lambda_for_class(class_def.class_def_idx)
            .is_some()
    {
        comments.push("Proven desugared lambda class.".to_string());
    }

    JavaClass {
        kind,
        modifiers,
        annotations,
        name: simple_name,
        descriptor: desc,
        type_params,
        superclass,
        interfaces,
        enum_constants,
        enum_constant_bodies,
        record_components,
        fields,
        methods,
        inner_classes,
        comments,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_method(
    ctx: &EmitCtx<'_>,
    owner_class: &ClassDef,
    owner_desc: &str,
    owner_simple_name: &str,
    owner_kind: &TypeKind,
    mdef: &MethodDef,
    is_companion: bool,
    stats: &mut EmitStats,
    unit_diag: &mut DiagnosticSink,
) -> Option<JavaMethod> {
    let mref = ctx.module.method(mdef.method_idx).ok()?;
    let proto = ctx.module.proto(mref.proto_idx).ok()?;
    let raw_name = ctx.module.string(mref.name_idx).ok()?.to_string_lossy();

    let kind = if raw_name == "<clinit>" {
        MethodKind::StaticInit
    } else if raw_name == "<init>" {
        MethodKind::Constructor
    } else {
        MethodKind::Regular
    };

    let method_sig = parse_method_sig(ctx.module, &mdef.annotations);
    let type_params = method_sig
        .as_ref()
        .map(|s| s.type_params.iter().map(format_type_param).collect())
        .unwrap_or_default();

    let return_type = match kind {
        MethodKind::Constructor | MethodKind::StaticInit => JavaType::Void,
        MethodKind::Regular => match &method_sig {
            Some(sig) => JavaType::from_generic_type(&sig.return_type),
            None => {
                let rdesc = ctx
                    .module
                    .type_desc(proto.return_type_idx)
                    .map(|s| s.to_string_lossy())
                    .unwrap_or_else(|_| "V".to_string());
                JavaType::from_descriptor(&rdesc)
            }
        },
    };

    let meta_params = extract_method_parameters(ctx.module, &mdef.annotations);
    let is_varargs = mdef.access_flags.contains(AccessFlags::VARARGS);
    let is_enum_ctor = *owner_kind == TypeKind::Enum && kind == MethodKind::Constructor;
    let param_count = proto.parameters.len();
    let mut params = Vec::with_capacity(param_count);

    let typed_opt = ctx.typed_methods.get(&mdef.method_idx);
    let has_this_param = typed_opt.is_some_and(|t| {
        t.ssa
            .params
            .first()
            .and_then(|&id| t.ssa.vars.get(id))
            .is_some_and(|v| v.is_this)
    });

    for (idx, &p_idx) in proto.parameters.iter().enumerate() {
        let p_ty = method_sig
            .as_ref()
            .and_then(|s| {
                let sig_idx = if is_enum_ctor {
                    idx.checked_sub(2)?
                } else {
                    idx
                };
                s.params.get(sig_idx)
            })
            .map(JavaType::from_generic_type)
            .unwrap_or_else(|| {
                let pdesc = ctx
                    .module
                    .type_desc(p_idx)
                    .map(|s| s.to_string_lossy())
                    .unwrap_or_else(|_| OBJECT_DESC.to_string());
                JavaType::from_descriptor(&pdesc)
            });

        let debug_name = mdef
            .parameter_names
            .get(idx)
            .and_then(|opt| *opt)
            .and_then(|sidx| ctx.module.string(sidx).ok().map(|s| s.to_string_lossy()));
        let meta_name = meta_params.get(idx).and_then(|(n, _)| n.clone());
        let is_final = meta_params
            .get(idx)
            .is_some_and(|(_, f)| (f & AccessFlags::FINAL) != 0);

        let ssa_name = typed_opt.and_then(|t| {
            let slot = if has_this_param { idx + 1 } else { idx };
            let &pid = t.ssa.params.get(slot)?;
            Some(ssa_var_name(t, pid))
        });

        let raw_pname = ssa_name
            .or(debug_name)
            .or(meta_name)
            .unwrap_or_else(|| format!("p{idx}"));
        let p_annos = mdef
            .parameter_annotations
            .get(idx)
            .map(|list| convert_annotations(ctx.module, list))
            .unwrap_or_default();

        params.push(JavaParam {
            ty: p_ty,
            name: sanitize_ident(&raw_pname),
            is_final,
            is_varargs: is_varargs && idx + 1 == param_count && p_ty_check(ctx.module, p_idx),
            annotations: p_annos,
        });
    }

    let mut throws = extract_throws(ctx.module, &mdef.annotations);
    if throws.is_empty()
        && kind == MethodKind::Regular
        && let Some(lw) = ctx.resugar.lambda_for_class(owner_class.class_def_idx)
        && let Ok(sam_mref) = ctx.module.method(lw.sam_method)
        && let Ok(sam_name) = ctx.module.string(sam_mref.name_idx)
        && sam_name.to_string_lossy() == raw_name
        && let Some((_, impl_mdef)) = ctx.methods_by_idx.get(&lw.impl_method)
    {
        throws = extract_throws(ctx.module, &impl_mdef.annotations);
    }
    let mut modifiers = modifiers_from_method_flags(mdef.access_flags, owner_kind, &kind);

    let is_companion_instance_stub =
        is_companion && (raw_name.starts_with("$default$") || raw_name.starts_with("$private$"));
    let companion_this = if is_companion_instance_stub && !params.is_empty() {
        Some(params.remove(0).name)
    } else {
        None
    };

    let mut comments = Vec::new();
    let body = if mdef.body.is_some() && !modifiers.is_abstract && !modifiers.is_native {
        if let (Some(cfg), Some(dom), Some(typed)) = (
            ctx.cfgs.get(&mdef.method_idx),
            ctx.doms.get(&mdef.method_idx),
            typed_opt,
        ) {
            let structured = structure_method(cfg, dom, typed, ctx.module, ctx.options);
            if structured.used_dispatcher_fallback {
                stats.dispatcher_fallbacks += 1;
            }
            for item in structured.diagnostics.items() {
                unit_diag.push(item.clone());
                stats.diagnostics.push(item.clone());
            }
            let stmts = recover_synchronized(structured.stmts);
            let stmts = recover_finally(stmts);
            let proven_twr: BTreeSet<String> = ctx
                .resugar
                .state
                .twrs
                .iter()
                .filter(|w| w.method_idx == mdef.method_idx)
                .map(|w| ssa_var_name(typed, w.resource_ssa))
                .collect();
            let stmts = if proven_twr.is_empty() {
                stmts
            } else {
                let mut local_types: BTreeMap<String, JavaType> = BTreeMap::new();
                for (id, _) in typed.ssa.vars.iter() {
                    if let Some(ir_ty) = typed.types.get(&id) {
                        local_types.insert(ssa_var_name(typed, id), JavaType::from_ir_type(ir_ty));
                    }
                }
                recover_twr(stmts, &proven_twr, &local_types)
            };
            let stmts = cleanup_control_flow(stmts);
            let mut stmts = recover_synchronized(stmts);

            if let Some(this_name) = &companion_this {
                replace_local_with_this(&mut stmts, this_name);
            }
            rewrite_stmts_resugar(ctx, &mut stmts);

            if kind == MethodKind::StaticInit {
                // Trim trailing empty return in static initializers.
                if matches!(stmts.last(), Some(JavaStmt::Return(None))) {
                    stmts.pop();
                }
            } else if kind == MethodKind::Constructor {
                if matches!(stmts.last(), Some(JavaStmt::Return(None))) {
                    stmts.pop();
                }
                if let Some(pos) = stmts.iter().position(|s| {
                    matches!(
                        s,
                        JavaStmt::Expr(JavaExpr::Invoke {
                            receiver: None,
                            owner: None,
                            name,
                            ..
                        }) if name == "super" || name == "this"
                    )
                }) && pos > 0
                {
                    let call = stmts.remove(pos);
                    stmts.insert(0, call);
                }
            } else if return_type == JavaType::Void
                && matches!(stmts.last(), Some(JavaStmt::Return(None)))
            {
                stmts.pop();
            }

            if modifiers.is_synchronized {
                unwrap_synchronized_method_body(&mut stmts);
            }
            let param_names: BTreeSet<String> = params.iter().map(|p| p.name.clone()).collect();
            declare_locals(
                &mut stmts,
                typed,
                ctx.hierarchy,
                &param_names,
                kind == MethodKind::Constructor,
            );
            dedup_catch_vars(&mut stmts);
            if kind == MethodKind::StaticInit {
                unqualify_own_static_writes(&mut stmts, owner_desc);
            }
            if is_enum_ctor {
                if params.len() >= 2 {
                    params.drain(0..2);
                }
                stmts.retain(|s| {
                    !matches!(
                        s,
                        JavaStmt::Expr(JavaExpr::Invoke {
                            receiver: None,
                            owner: None,
                            name,
                            ..
                        }) if name == "super"
                    )
                });
                for stmt in &mut stmts {
                    if let JavaStmt::Expr(JavaExpr::Invoke {
                        receiver: None,
                        owner: None,
                        name,
                        args,
                        ..
                    }) = stmt
                        && name == "this"
                        && args.len() >= 2
                    {
                        args.drain(0..2);
                    }
                }
            } else if *owner_kind == TypeKind::Record && kind == MethodKind::Constructor {
                stmts.retain(|s| {
                    !matches!(
                        s,
                        JavaStmt::Expr(JavaExpr::Invoke {
                            receiver: None,
                            owner: None,
                            name,
                            ..
                        }) if name == "super"
                    )
                });
            }

            if *owner_kind == TypeKind::Interface
                && !modifiers.is_static
                && modifiers.visibility != Some("private")
            {
                modifiers.is_default = true;
            }
            Some(stmts)
        } else {
            comments.push("Method body could not be lifted to IR.".to_string());
            Some(Vec::new())
        }
    } else {
        None
    };

    let is_override = kind == MethodKind::Regular
        && !modifiers.is_static
        && modifiers.visibility != Some("private")
        && is_override_method(ctx, owner_class, owner_desc, &raw_name, &proto.parameters);

    let name = match kind {
        MethodKind::Constructor => owner_simple_name.to_string(),
        MethodKind::StaticInit => String::new(),
        MethodKind::Regular => sanitize_ident(&raw_name),
    };

    Some(JavaMethod {
        kind,
        modifiers,
        annotations: convert_annotations(ctx.module, &mdef.annotations),
        type_params,
        return_type,
        name,
        params,
        throws,
        body,
        comments,
        is_override,
    })
}

fn p_ty_check(module: &DexModule, type_idx: dexutils_dex::types::TypeIdx) -> bool {
    module
        .type_desc(type_idx)
        .ok()
        .is_some_and(|s| s.to_string_lossy().starts_with('['))
}

fn is_override_method(
    ctx: &EmitCtx<'_>,
    owner_class: &ClassDef,
    owner_desc: &str,
    method_name: &str,
    param_types: &[dexutils_dex::types::TypeIdx],
) -> bool {
    let mut param_descs = Vec::with_capacity(param_types.len());
    for &p in param_types {
        if let Ok(d) = ctx.module.type_desc(p) {
            param_descs.push(d.to_string_lossy());
        } else {
            return false;
        }
    }

    let mut queue = Vec::new();
    let mut seen = BTreeSet::new();
    seen.insert(owner_desc.to_string());
    if let Some(sup) = ctx.hierarchy.superclass(owner_desc) {
        queue.push(sup.to_string());
    }
    if let Some(entry) = ctx.hierarchy.entry(owner_desc) {
        for iface in &entry.interfaces {
            queue.push(iface.clone());
        }
    }
    let _ = owner_class;

    while let Some(ancestor) = queue.pop() {
        if !seen.insert(ancestor.clone()) {
            continue;
        }
        if let Some(&anc_def) = ctx.classes_by_desc.get(&ancestor) {
            for m in &anc_def.virtual_methods {
                let Ok(mref) = ctx.module.method(m.method_idx) else {
                    continue;
                };
                if ctx
                    .module
                    .string(mref.name_idx)
                    .ok()
                    .map(|s| s.to_string_lossy())
                    .as_deref()
                    != Some(method_name)
                {
                    continue;
                }
                let Ok(proto) = ctx.module.proto(mref.proto_idx) else {
                    continue;
                };
                if proto.parameters.len() != param_descs.len() {
                    continue;
                }
                let same_params =
                    proto
                        .parameters
                        .iter()
                        .zip(&param_descs)
                        .all(|(&idx, expected)| {
                            ctx.module
                                .type_desc(idx)
                                .ok()
                                .map(|s| s.to_string_lossy())
                                .as_deref()
                                == Some(expected.as_str())
                        });
                if same_params {
                    return true;
                }
            }
        }
        if let Some(sup) = ctx.hierarchy.superclass(&ancestor) {
            queue.push(sup.to_string());
        }
        if let Some(entry) = ctx.hierarchy.entry(&ancestor) {
            for iface in &entry.interfaces {
                queue.push(iface.clone());
            }
        }
    }

    false
}

fn modifiers_from_class_flags(
    flags: AccessFlags,
    kind: &TypeKind,
    is_nested: bool,
) -> JavaModifiers {
    let visibility = if flags.contains(AccessFlags::PUBLIC) {
        Some("public")
    } else if is_nested && flags.contains(AccessFlags::PROTECTED) {
        Some("protected")
    } else if is_nested && flags.contains(AccessFlags::PRIVATE) {
        Some("private")
    } else {
        None
    };

    JavaModifiers {
        visibility,
        is_static: is_nested && flags.is_static(),
        is_final: flags.is_final() && matches!(kind, TypeKind::Class),
        is_abstract: flags.contains(AccessFlags::ABSTRACT) && matches!(kind, TypeKind::Class),
        is_strictfp: flags.contains(AccessFlags::STRICTFP),
        ..JavaModifiers::default()
    }
}

fn modifiers_from_field_flags(flags: AccessFlags, owner_kind: &TypeKind) -> JavaModifiers {
    if matches!(owner_kind, TypeKind::Interface | TypeKind::Annotation) {
        return JavaModifiers::default();
    }
    let visibility = if flags.contains(AccessFlags::PUBLIC) {
        Some("public")
    } else if flags.contains(AccessFlags::PROTECTED) {
        Some("protected")
    } else if flags.contains(AccessFlags::PRIVATE) {
        Some("private")
    } else {
        None
    };
    JavaModifiers {
        visibility,
        is_static: flags.is_static(),
        is_final: flags.is_final(),
        is_volatile: flags.contains(AccessFlags::VOLATILE),
        is_transient: flags.contains(AccessFlags::TRANSIENT),
        ..JavaModifiers::default()
    }
}

fn modifiers_from_method_flags(
    flags: AccessFlags,
    owner_kind: &TypeKind,
    method_kind: &MethodKind,
) -> JavaModifiers {
    if *method_kind == MethodKind::StaticInit {
        return JavaModifiers::default();
    }
    let visibility = if *owner_kind == TypeKind::Enum && *method_kind == MethodKind::Constructor {
        None
    } else if flags.contains(AccessFlags::PUBLIC) {
        Some("public")
    } else if flags.contains(AccessFlags::PROTECTED) {
        Some("protected")
    } else if flags.contains(AccessFlags::PRIVATE) {
        Some("private")
    } else {
        None
    };
    JavaModifiers {
        visibility,
        is_static: flags.is_static(),
        is_final: flags.is_final() && *method_kind != MethodKind::Constructor,
        is_abstract: flags.contains(AccessFlags::ABSTRACT)
            && *owner_kind != TypeKind::Interface
            && *owner_kind != TypeKind::Annotation,
        is_synchronized: flags.contains(AccessFlags::SYNCHRONIZED)
            || flags.contains(AccessFlags::DECLARED_SYNCHRONIZED),
        is_native: flags.contains(AccessFlags::NATIVE),
        is_strictfp: flags.contains(AccessFlags::STRICTFP),
        ..JavaModifiers::default()
    }
}

fn convert_annotations(module: &DexModule, items: &[AnnotationItem]) -> Vec<JavaAnnotation> {
    let mut out = Vec::new();
    for item in items {
        if item.visibility == AnnotationVisibility::System {
            continue;
        }
        let Ok(desc_m) = module.type_desc(item.annotation.type_idx) else {
            continue;
        };
        let desc = desc_m.to_string_lossy();
        if desc.starts_with("Ldalvik/annotation/") {
            continue;
        }
        let mut elements = Vec::new();
        for elem in &item.annotation.elements {
            let Ok(name_m) = module.string(elem.name_idx) else {
                continue;
            };
            let name = name_m.to_string_lossy();
            let Some(val) = encoded_value_to_expr(module, &elem.value, &JavaType::Void) else {
                continue;
            };
            elements.push((name, val));
        }
        out.push(JavaAnnotation {
            type_desc: desc,
            elements,
        });
    }
    out
}

fn encoded_value_to_expr(
    module: &DexModule,
    val: &EncodedValue,
    hint: &JavaType,
) -> Option<JavaExpr> {
    match val {
        EncodedValue::Byte(v) => Some(JavaExpr::Lit(Literal::Byte(*v))),
        EncodedValue::Short(v) => Some(JavaExpr::Lit(Literal::Short(*v))),
        EncodedValue::Char(v) => Some(JavaExpr::Lit(Literal::Char(*v))),
        EncodedValue::Int(v) => {
            if *hint == JavaType::Boolean {
                Some(JavaExpr::Lit(Literal::Boolean(*v != 0)))
            } else {
                Some(JavaExpr::Lit(Literal::Int(*v)))
            }
        }
        EncodedValue::Long(v) => Some(JavaExpr::Lit(Literal::Long(*v))),
        EncodedValue::FloatBits(b) => Some(JavaExpr::Lit(Literal::FloatBits(*b))),
        EncodedValue::DoubleBits(b) => Some(JavaExpr::Lit(Literal::DoubleBits(*b))),
        EncodedValue::String(idx) => module
            .string(*idx)
            .ok()
            .cloned()
            .map(|s| JavaExpr::Lit(Literal::String(s))),
        EncodedValue::Type(idx) => module.type_desc(*idx).ok().map(|s| {
            JavaExpr::Lit(Literal::Class(JavaType::from_descriptor(
                &s.to_string_lossy(),
            )))
        }),
        EncodedValue::Enum(fidx) => {
            let fref = module.field(*fidx).ok()?;
            let owner = module.type_desc(fref.class_idx).ok()?.to_string_lossy();
            let name = module.string(fref.name_idx).ok()?.to_string_lossy();
            Some(JavaExpr::Field {
                receiver: None,
                owner: JavaType::from_descriptor(&owner),
                name,
            })
        }
        EncodedValue::Array(items) => {
            let mut elems = Vec::with_capacity(items.len());
            for item in items {
                elems.push(encoded_value_to_expr(module, item, &JavaType::Void)?);
            }
            Some(JavaExpr::ArrayInit {
                elem_type: JavaType::Class {
                    descriptor: OBJECT_DESC.to_string(),
                    type_args: Vec::new(),
                },
                elements: elems,
            })
        }
        EncodedValue::Null => Some(JavaExpr::Lit(Literal::Null)),
        EncodedValue::Boolean(b) => Some(JavaExpr::Lit(Literal::Boolean(*b))),
        _ => None,
    }
}

fn find_system_annotation<'a>(
    module: &DexModule,
    items: &'a [AnnotationItem],
    target_desc: &str,
) -> Option<&'a AnnotationItem> {
    items.iter().find(|item| {
        item.visibility == AnnotationVisibility::System
            && module
                .type_desc(item.annotation.type_idx)
                .ok()
                .map(|s| s.to_string_lossy())
                .as_deref()
                == Some(target_desc)
    })
}

fn extract_enclosing_class(module: &DexModule, items: &[AnnotationItem]) -> Option<String> {
    let ann = find_system_annotation(module, items, ENCLOSING_CLASS_DESC)?;
    let elem = ann.annotation.elements.iter().find(|e| {
        module
            .string(e.name_idx)
            .ok()
            .map(|s| s.to_string_lossy())
            .as_deref()
            == Some("value")
    })?;
    match elem.value {
        EncodedValue::Type(tidx) => module.type_desc(tidx).ok().map(|s| s.to_string_lossy()),
        _ => None,
    }
}

fn extract_inner_class_info(
    module: &DexModule,
    items: &[AnnotationItem],
) -> Option<(u32, Option<String>)> {
    let ann = find_system_annotation(module, items, INNER_CLASS_DESC)?;
    let mut flags = 0u32;
    let mut name = None;
    for elem in &ann.annotation.elements {
        let key = module.string(elem.name_idx).ok()?.to_string_lossy();
        match (key.as_str(), &elem.value) {
            ("accessFlags", EncodedValue::Int(v)) => flags = *v as u32,
            ("name", EncodedValue::String(sidx)) => {
                name = module.string(*sidx).ok().map(|s| s.to_string_lossy());
            }
            ("name", EncodedValue::Null) => name = None,
            _ => {}
        }
    }
    Some((flags, name))
}

fn extract_throws(module: &DexModule, items: &[AnnotationItem]) -> Vec<JavaType> {
    let Some(ann) = find_system_annotation(module, items, THROWS_DESC) else {
        return Vec::new();
    };
    let Some(elem) = ann.annotation.elements.iter().find(|e| {
        module
            .string(e.name_idx)
            .ok()
            .map(|s| s.to_string_lossy())
            .as_deref()
            == Some("value")
    }) else {
        return Vec::new();
    };
    let EncodedValue::Array(values) = &elem.value else {
        return Vec::new();
    };
    values
        .iter()
        .filter_map(|v| match v {
            EncodedValue::Type(tidx) => module
                .type_desc(*tidx)
                .ok()
                .map(|s| JavaType::from_descriptor(&s.to_string_lossy())),
            _ => None,
        })
        .collect()
}

fn extract_method_parameters(
    module: &DexModule,
    items: &[AnnotationItem],
) -> Vec<(Option<String>, u32)> {
    let Some(ann) = find_system_annotation(module, items, METHOD_PARAMETERS_DESC) else {
        return Vec::new();
    };
    let mut names: Vec<Option<String>> = Vec::new();
    let mut flags: Vec<u32> = Vec::new();
    for elem in &ann.annotation.elements {
        let Ok(key_m) = module.string(elem.name_idx) else {
            continue;
        };
        let key = key_m.to_string_lossy();
        match (key.as_str(), &elem.value) {
            ("names", EncodedValue::Array(arr)) => {
                names = arr
                    .iter()
                    .map(|v| match v {
                        EncodedValue::String(sidx) => {
                            module.string(*sidx).ok().map(|s| s.to_string_lossy())
                        }
                        _ => None,
                    })
                    .collect();
            }
            ("accessFlags", EncodedValue::Array(arr)) => {
                flags = arr
                    .iter()
                    .map(|v| match v {
                        EncodedValue::Int(i) => *i as u32,
                        _ => 0,
                    })
                    .collect();
            }
            _ => {}
        }
    }
    let len = names.len().max(flags.len());
    (0..len)
        .map(|i| {
            (
                names.get(i).cloned().flatten(),
                flags.get(i).copied().unwrap_or(0),
            )
        })
        .collect()
}

fn parse_class_sig(module: &DexModule, items: &[AnnotationItem]) -> Option<ClassSignature> {
    let raw = extract_signature_string(module, items)?;
    let _ = SIGNATURE_DESC;
    parse_class_signature(&raw).ok()
}

fn parse_field_sig(module: &DexModule, items: &[AnnotationItem]) -> Option<FieldSignature> {
    let raw = extract_signature_string(module, items)?;
    parse_field_signature(&raw).ok()
}

fn parse_method_sig(module: &DexModule, items: &[AnnotationItem]) -> Option<MethodSignature> {
    let raw = extract_signature_string(module, items)?;
    parse_method_signature(&raw).ok()
}

fn format_type_param(tp: &TypeParam) -> String {
    let mut bounds = Vec::new();
    if let Some(cb) = &tp.class_bound {
        let s = cb.display_java();
        if s != "java.lang.Object" {
            bounds.push(s);
        }
    }
    for ib in &tp.interface_bounds {
        bounds.push(ib.display_java());
    }
    if bounds.is_empty() {
        tp.name.clone()
    } else {
        format!("{} extends {}", tp.name, bounds.join(" & "))
    }
}

fn matches_class_filter(desc: &str, filter: Option<&[String]>) -> bool {
    let Some(list) = filter else {
        return true;
    };
    let dotted = desc
        .strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .map(|s| s.replace('/', "."));
    list.iter()
        .any(|entry| entry == desc || dotted.as_deref() == Some(entry.as_str()))
}

fn is_simple_ident(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_' || first == '$')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

fn sanitize_type_name(raw: &str) -> String {
    let clean: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '$' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "Class_".to_string()
    } else {
        clean
    }
}

fn sanitize_ident(raw: &str) -> String {
    let clean: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '$' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() || is_java_keyword(&clean) {
        format!("{clean}_")
    } else {
        clean
    }
}

fn is_java_keyword(s: &str) -> bool {
    matches!(
        s,
        "abstract"
            | "assert"
            | "boolean"
            | "break"
            | "byte"
            | "case"
            | "catch"
            | "char"
            | "class"
            | "const"
            | "continue"
            | "default"
            | "do"
            | "double"
            | "else"
            | "enum"
            | "extends"
            | "false"
            | "final"
            | "finally"
            | "float"
            | "for"
            | "goto"
            | "if"
            | "implements"
            | "import"
            | "instanceof"
            | "int"
            | "interface"
            | "long"
            | "native"
            | "new"
            | "null"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "return"
            | "short"
            | "static"
            | "strictfp"
            | "super"
            | "switch"
            | "synchronized"
            | "this"
            | "throw"
            | "throws"
            | "transient"
            | "true"
            | "try"
            | "void"
            | "volatile"
            | "while"
            | "record"
            | "sealed"
            | "permits"
            | "var"
            | "yield"
            | "_"
    )
}

fn compute_nested_names(
    module: &DexModule,
    classes_by_idx: &BTreeMap<ClassIdx, &ClassDef>,
    nested_set: &BTreeSet<ClassIdx>,
    inner_children: &BTreeMap<ClassIdx, Vec<ClassIdx>>,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut stack: Vec<(ClassIdx, String)> = Vec::new();
    for class in &module.classes {
        if nested_set.contains(&class.class_def_idx) {
            continue;
        }
        if let Ok(desc) = module.type_desc(class.type_idx) {
            let base = JavaType::from_descriptor(&desc.to_string_lossy())
                .simple_name()
                .to_string();
            stack.push((class.class_def_idx, sanitize_type_name(&base)));
        }
    }
    while let Some((parent_idx, parent_prefix)) = stack.pop() {
        let Some(children) = inner_children.get(&parent_idx) else {
            continue;
        };
        for &child_idx in children {
            let Some(&child_def) = classes_by_idx.get(&child_idx) else {
                continue;
            };
            let Ok(child_desc_m) = module.type_desc(child_def.type_idx) else {
                continue;
            };
            let child_desc = child_desc_m.to_string_lossy();
            let simple = extract_inner_class_info(module, &child_def.annotations)
                .and_then(|(_, n)| n)
                .unwrap_or_else(|| {
                    JavaType::from_descriptor(&child_desc)
                        .simple_name()
                        .to_string()
                });
            let dotted = format!("{parent_prefix}.{}", sanitize_type_name(&simple));
            out.insert(child_desc, dotted.clone());
            stack.push((child_idx, dotted));
        }
    }
    out
}

fn build_nest_bridge_map(
    module: &DexModule,
    resugar: &ResugarResult,
    inner_children: &BTreeMap<ClassIdx, Vec<ClassIdx>>,
    classes_by_desc: &BTreeMap<String, &ClassDef>,
) -> BTreeMap<(String, String, usize), NestBridgeKind> {
    let mut parent_of: BTreeMap<ClassIdx, ClassIdx> = BTreeMap::new();
    for (&parent, children) in inner_children {
        for &child in children {
            parent_of.insert(child, parent);
        }
    }
    let top_level_of = |mut cid: ClassIdx| -> ClassIdx {
        let mut hops = 0usize;
        while let Some(&p) = parent_of.get(&cid) {
            cid = p;
            hops += 1;
            if hops > 64 {
                break;
            }
        }
        cid
    };

    let mut map = BTreeMap::new();
    for w in &resugar.state.nest_bridges {
        let Ok(mref) = module.method(w.bridge_method) else {
            continue;
        };
        let Ok(owner) = module.type_desc(mref.class_idx) else {
            continue;
        };
        let owner_s = owner.to_string_lossy();
        let owner_top = classes_by_desc
            .get(&owner_s)
            .map(|c| top_level_of(c.class_def_idx));
        let cross_file = w.callers.iter().any(|&caller_midx| {
            let Ok(cmref) = module.method(caller_midx) else {
                return true;
            };
            let Ok(cdesc) = module.type_desc(cmref.class_idx) else {
                return true;
            };
            let caller_top = classes_by_desc
                .get(&cdesc.to_string_lossy())
                .map(|c| top_level_of(c.class_def_idx));
            caller_top != owner_top
        });
        if cross_file {
            continue;
        }
        let Ok(name) = module.string(mref.name_idx) else {
            continue;
        };
        let Ok(proto) = module.proto(mref.proto_idx) else {
            continue;
        };
        map.insert(
            (owner_s, name.to_string_lossy(), proto.parameters.len()),
            w.kind,
        );
    }
    map
}

fn build_companion_map(
    module: &DexModule,
    classes_by_idx: &BTreeMap<ClassIdx, &ClassDef>,
    resugar: &ResugarResult,
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for w in &resugar.state.interface_companions {
        let (Some(&comp_cls), Some(&iface_cls)) = (
            classes_by_idx.get(&w.companion_class),
            classes_by_idx.get(&w.interface_class),
        ) else {
            continue;
        };
        if let (Ok(cd), Ok(id)) = (
            module.type_desc(comp_cls.type_idx),
            module.type_desc(iface_cls.type_idx),
        ) {
            map.insert(cd.to_string_lossy(), id.to_string_lossy());
        }
    }
    map
}

fn sort_enum_constants(
    module: &DexModule,
    typed_methods: &BTreeMap<MethodIdx, TypedSsaFunc>,
    classes_by_desc: &BTreeMap<String, &ClassDef>,
    class_def: &ClassDef,
    enum_constants: &mut [(String, Vec<JavaExpr>)],
) -> BTreeMap<String, String> {
    let mut const_subclasses: BTreeMap<String, String> = BTreeMap::new();
    let Some(clinit) = class_def.direct_methods.iter().find(|m| {
        module
            .method(m.method_idx)
            .ok()
            .and_then(|mr| module.string(mr.name_idx).ok())
            .is_some_and(|s| s.to_string_lossy() == "<clinit>")
    }) else {
        return const_subclasses;
    };
    let Some(typed) = typed_methods.get(&clinit.method_idx) else {
        return const_subclasses;
    };
    let enum_desc = module
        .type_desc(class_def.type_idx)
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();
    let mut order: BTreeMap<String, usize> = BTreeMap::new();
    let mut const_exprs: BTreeMap<dexutils_ir::SsaId, JavaExpr> = BTreeMap::new();
    let mut obj_ctor_args: BTreeMap<dexutils_ir::SsaId, Vec<JavaExpr>> = BTreeMap::new();
    let mut obj_subclass: BTreeMap<dexutils_ir::SsaId, String> = BTreeMap::new();
    let mut extracted_args: BTreeMap<String, Vec<JavaExpr>> = BTreeMap::new();
    let mut next_idx: usize = 0;

    for (_, inst) in typed.ssa.insts.iter() {
        match &inst.op {
            dexutils_ir::SsaOp::Const {
                dst, bits, is_wide, ..
            } => {
                let value = bits;
                let expr = match typed.types.get(dst) {
                    Some(dexutils_ir::IrType::Boolean) => {
                        JavaExpr::Lit(Literal::Boolean(*value != 0))
                    }
                    Some(dexutils_ir::IrType::Byte) => JavaExpr::Lit(Literal::Byte(*value as i8)),
                    Some(dexutils_ir::IrType::Short) => {
                        JavaExpr::Lit(Literal::Short(*value as i16))
                    }
                    Some(dexutils_ir::IrType::Char) => JavaExpr::Lit(Literal::Char(*value as u16)),
                    Some(dexutils_ir::IrType::Float) => {
                        JavaExpr::Lit(Literal::FloatBits(*value as u32))
                    }
                    Some(dexutils_ir::IrType::Double) => {
                        JavaExpr::Lit(Literal::DoubleBits(*value as u64))
                    }
                    Some(dexutils_ir::IrType::Long) => JavaExpr::Lit(Literal::Long(*value)),
                    Some(dexutils_ir::IrType::Null) if !*is_wide && *value == 0 => {
                        JavaExpr::Lit(Literal::Null)
                    }
                    _ if *is_wide => JavaExpr::Lit(Literal::Long(*value)),
                    _ => JavaExpr::Lit(Literal::Int(*value as i32)),
                };
                const_exprs.insert(*dst, expr);
            }
            dexutils_ir::SsaOp::ConstString { dst, string_idx } => {
                if let Ok(s) = module.string(*string_idx) {
                    const_exprs.insert(*dst, JavaExpr::Lit(Literal::String(s.clone())));
                }
            }
            dexutils_ir::SsaOp::Invoke {
                method: Some(midx),
                args,
                ..
            } if args.len() >= 3 => {
                if let Ok(mref) = module.method(*midx)
                    && let Ok(mname) = module.string(mref.name_idx)
                    && mname.to_string_lossy() == "<init>"
                    && let Ok(proto) = module.proto(mref.proto_idx)
                {
                    let owner_desc = module
                        .type_desc(mref.class_idx)
                        .map(|d| d.to_string_lossy())
                        .unwrap_or_default();
                    let is_enum_subclass = owner_desc != enum_desc
                        && classes_by_desc.get(&owner_desc).is_some_and(|c| {
                            c.superclass_idx.is_some_and(|sup_tidx| {
                                module
                                    .type_desc(sup_tidx)
                                    .is_ok_and(|d| d.to_string_lossy() == enum_desc)
                            })
                        });
                    if is_enum_subclass {
                        obj_subclass.insert(args[0], owner_desc);
                    }
                    let mut user_params: Vec<_> =
                        proto.parameters.iter().skip(2).copied().collect();
                    if is_enum_subclass
                        && let Some(&last_p) = user_params.last()
                        && let Ok(last_d) = module.type_desc(last_p)
                        && last_d.to_string_lossy().ends_with("-IA;")
                    {
                        user_params.pop();
                    }
                    let mut ctor_args = Vec::new();
                    for (slot, _p_idx) in (3usize..).zip(user_params.iter()) {
                        if let Some(&arg_id) = args.get(slot)
                            && let Some(e) = const_exprs.get(&arg_id)
                        {
                            ctor_args.push(e.clone());
                        }
                    }
                    if ctor_args.len() == user_params.len() {
                        obj_ctor_args.insert(args[0], ctor_args);
                    }
                }
            }
            dexutils_ir::SsaOp::Sput { src, field_idx, .. } => {
                if let Ok(fref) = module.field(*field_idx)
                    && let Ok(fname) = module.string(fref.name_idx)
                {
                    let fname = fname.to_string_lossy();
                    if enum_constants.iter().any(|(n, _)| n == &fname) {
                        order.entry(fname.clone()).or_insert(next_idx);
                        next_idx += 1;
                        if let Some(a) = obj_ctor_args.get(src) {
                            extracted_args.insert(fname.clone(), a.clone());
                        }
                        if let Some(sd) = obj_subclass.get(src) {
                            const_subclasses.insert(fname, sd.clone());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for (name, args) in enum_constants.iter_mut() {
        if let Some(extracted) = extracted_args.remove(name) {
            *args = extracted;
        }
    }
    enum_constants.sort_by_key(|(name, _)| order.get(name).copied().unwrap_or(usize::MAX));
    const_subclasses
}

fn replace_local_with_this(stmts: &mut [JavaStmt], local_name: &str) {
    for stmt in stmts {
        visit_stmt_exprs_mut(stmt, &mut |expr| {
            if matches!(expr, JavaExpr::Local(n) if n == local_name) {
                *expr = JavaExpr::This;
            }
        });
    }
}

fn rewrite_stmts_resugar(ctx: &EmitCtx<'_>, stmts: &mut [JavaStmt]) {
    for stmt in stmts {
        visit_stmt_exprs_mut(stmt, &mut |expr| {
            rewrite_expr_resugar(ctx, expr);
        });
    }
}

fn is_interface_desc(ctx: &EmitCtx<'_>, descriptor: &str) -> bool {
    if let Some(cdef) = ctx.classes_by_desc.get(descriptor) {
        return cdef.access_flags.contains(AccessFlags::INTERFACE);
    }
    ctx.hierarchy.is_interface(descriptor)
}

fn is_redundant_interface_default_trampoline(method: &JavaMethod, iface_desc: &str) -> bool {
    if method.kind != MethodKind::Regular || method.modifiers.is_static {
        return false;
    }
    let Some(body) = &method.body else {
        return false;
    };
    if body.len() != 1 {
        return false;
    }
    let call = match &body[0] {
        JavaStmt::Return(Some(expr)) => expr,
        JavaStmt::Expr(expr) if method.return_type == JavaType::Void => expr,
        _ => return false,
    };
    let JavaExpr::Invoke {
        receiver: None,
        owner: Some(JavaType::Class { descriptor, .. }),
        name,
        args,
        is_super: true,
    } = call
    else {
        return false;
    };
    descriptor == iface_desc
        && name == &method.name
        && args.len() == method.params.len()
        && args
            .iter()
            .zip(method.params.iter())
            .all(|(a, p)| matches!(a, JavaExpr::Local(n) if n == &p.name))
}

fn rewrite_expr_resugar(ctx: &EmitCtx<'_>, expr: &mut JavaExpr) {
    if let JavaExpr::New {
        ty: JavaType::Class { descriptor, .. },
        args,
    } = expr
        && let Some(NestBridgeKind::ConstructorTag { target_ctor }) = ctx
            .nest_bridges_by_sig
            .get(&(descriptor.clone(), "<init>".to_string(), args.len()))
            .copied()
        && let Ok(mref) = ctx.module.method(target_ctor)
        && let Ok(proto) = ctx.module.proto(mref.proto_idx)
        && args.len() == proto.parameters.len() + 1
    {
        args.pop();
        return;
    }

    let JavaExpr::Invoke {
        receiver,
        owner: Some(JavaType::Class { descriptor, .. }),
        name,
        args,
        is_super,
    } = expr
    else {
        return;
    };

    if *is_super && is_interface_desc(ctx, descriptor) {
        *receiver = None;
        return;
    }

    if name.contains('-') {
        let sanitized = sanitize_ident(name);
        if ctx
            .nest_bridges_by_sig
            .contains_key(&(descriptor.clone(), name.clone(), args.len()))
        {
            // Will be unwrapped right below.
        } else {
            *name = sanitized;
            return;
        }
    }

    // Rewrite proven nest-bridge calls directly to the underlying member access.
    if receiver.is_none()
        && let Some(&kind) =
            ctx.nest_bridges_by_sig
                .get(&(descriptor.clone(), name.clone(), args.len()))
    {
        match kind {
            NestBridgeKind::InstanceGet(fidx) if args.len() == 1 => {
                if let Ok(fref) = ctx.module.field(fidx)
                    && let (Ok(owner_d), Ok(fname)) = (
                        ctx.module.type_desc(fref.class_idx),
                        ctx.module.string(fref.name_idx),
                    )
                {
                    let recv = args.remove(0);
                    *expr = JavaExpr::Field {
                        receiver: Some(Box::new(recv)),
                        owner: JavaType::from_descriptor(&owner_d.to_string_lossy()),
                        name: sanitize_ident(&fname.to_string_lossy()),
                    };
                    return;
                }
            }
            NestBridgeKind::StaticGet(fidx) if args.is_empty() => {
                if let Ok(fref) = ctx.module.field(fidx)
                    && let (Ok(owner_d), Ok(fname)) = (
                        ctx.module.type_desc(fref.class_idx),
                        ctx.module.string(fref.name_idx),
                    )
                {
                    *expr = JavaExpr::Field {
                        receiver: None,
                        owner: JavaType::from_descriptor(&owner_d.to_string_lossy()),
                        name: sanitize_ident(&fname.to_string_lossy()),
                    };
                    return;
                }
            }
            NestBridgeKind::InstancePut(fidx) if args.len() == 2 => {
                if let Ok(fref) = ctx.module.field(fidx)
                    && let (Ok(owner_d), Ok(fname)) = (
                        ctx.module.type_desc(fref.class_idx),
                        ctx.module.string(fref.name_idx),
                    )
                {
                    let val = args.remove(1);
                    let recv = args.remove(0);
                    *expr = JavaExpr::Assign {
                        target: Box::new(JavaExpr::Field {
                            receiver: Some(Box::new(recv)),
                            owner: JavaType::from_descriptor(&owner_d.to_string_lossy()),
                            name: sanitize_ident(&fname.to_string_lossy()),
                        }),
                        op: None,
                        value: Box::new(val),
                    };
                    return;
                }
            }
            NestBridgeKind::StaticPut(fidx) if args.len() == 1 => {
                if let Ok(fref) = ctx.module.field(fidx)
                    && let (Ok(owner_d), Ok(fname)) = (
                        ctx.module.type_desc(fref.class_idx),
                        ctx.module.string(fref.name_idx),
                    )
                {
                    let val = args.remove(0);
                    *expr = JavaExpr::Assign {
                        target: Box::new(JavaExpr::Field {
                            receiver: None,
                            owner: JavaType::from_descriptor(&owner_d.to_string_lossy()),
                            name: sanitize_ident(&fname.to_string_lossy()),
                        }),
                        op: None,
                        value: Box::new(val),
                    };
                    return;
                }
            }
            NestBridgeKind::InvokeInstance(midx) | NestBridgeKind::InvokeDirect(midx)
                if !args.is_empty() =>
            {
                if let Ok(mref) = ctx.module.method(midx)
                    && let (Ok(owner_d), Ok(mname)) = (
                        ctx.module.type_desc(mref.class_idx),
                        ctx.module.string(mref.name_idx),
                    )
                {
                    let recv = args.remove(0);
                    let call_args = std::mem::take(args);
                    *expr = JavaExpr::Invoke {
                        receiver: Some(Box::new(recv)),
                        owner: Some(JavaType::from_descriptor(&owner_d.to_string_lossy())),
                        name: sanitize_ident(&mname.to_string_lossy()),
                        args: call_args,
                        is_super: false,
                    };
                    return;
                }
            }
            NestBridgeKind::InvokeStatic(midx) => {
                if let Ok(mref) = ctx.module.method(midx)
                    && let (Ok(owner_d), Ok(mname)) = (
                        ctx.module.type_desc(mref.class_idx),
                        ctx.module.string(mref.name_idx),
                    )
                {
                    let call_args = std::mem::take(args);
                    *expr = JavaExpr::Invoke {
                        receiver: None,
                        owner: Some(JavaType::from_descriptor(&owner_d.to_string_lossy())),
                        name: sanitize_ident(&mname.to_string_lossy()),
                        args: call_args,
                        is_super: false,
                    };
                    return;
                }
            }
            NestBridgeKind::ConstructorTag { .. } => {}
            _ => {}
        }
    }

    // Rewrite proven interface-companion `$default$` / `$private$` / static calls.
    if receiver.is_none()
        && let Some(iface_desc) = ctx.companion_to_iface.get(descriptor)
    {
        if let Some(rest) = name.strip_prefix("$default$")
            && !args.is_empty()
        {
            let recv = args.remove(0);
            let call_args = std::mem::take(args);
            let iface_ty = JavaType::from_descriptor(iface_desc);
            if matches!(recv, JavaExpr::This) {
                *expr = JavaExpr::Invoke {
                    receiver: None,
                    owner: Some(iface_ty),
                    name: sanitize_ident(rest),
                    args: call_args,
                    is_super: true,
                };
            } else {
                *expr = JavaExpr::Invoke {
                    receiver: Some(Box::new(recv)),
                    owner: Some(iface_ty),
                    name: sanitize_ident(rest),
                    args: call_args,
                    is_super: false,
                };
            }
        } else if let Some(rest) = name.strip_prefix("$private$")
            && !args.is_empty()
        {
            let recv = args.remove(0);
            let call_args = std::mem::take(args);
            *expr = JavaExpr::Invoke {
                receiver: Some(Box::new(recv)),
                owner: Some(JavaType::from_descriptor(iface_desc)),
                name: sanitize_ident(rest),
                args: call_args,
                is_super: false,
            };
        } else {
            *descriptor = iface_desc.clone();
        }
    }
}

fn visit_stmt_exprs_mut(stmt: &mut JavaStmt, f: &mut impl FnMut(&mut JavaExpr)) {
    match stmt {
        JavaStmt::Empty | JavaStmt::Comment(_) | JavaStmt::Break(_) | JavaStmt::Continue(_) => {}
        JavaStmt::Expr(e) | JavaStmt::Throw(e) => visit_expr_mut(e, f),
        JavaStmt::Return(Some(e)) => visit_expr_mut(e, f),
        JavaStmt::Return(None) => {}
        JavaStmt::VarDecl { init: Some(e), .. } => visit_expr_mut(e, f),
        JavaStmt::VarDecl { init: None, .. } => {}
        JavaStmt::Block { stmts, .. } => {
            for s in stmts {
                visit_stmt_exprs_mut(s, f);
            }
        }
        JavaStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            visit_expr_mut(cond, f);
            for s in then_body {
                visit_stmt_exprs_mut(s, f);
            }
            for s in else_body {
                visit_stmt_exprs_mut(s, f);
            }
        }
        JavaStmt::While { cond, body, .. } | JavaStmt::DoWhile { body, cond, .. } => {
            visit_expr_mut(cond, f);
            for s in body {
                visit_stmt_exprs_mut(s, f);
            }
        }
        JavaStmt::For {
            init,
            cond,
            step,
            body,
            ..
        } => {
            for s in init {
                visit_stmt_exprs_mut(s, f);
            }
            if let Some(c) = cond {
                visit_expr_mut(c, f);
            }
            for e in step {
                visit_expr_mut(e, f);
            }
            for s in body {
                visit_stmt_exprs_mut(s, f);
            }
        }
        JavaStmt::ForEach { iterable, body, .. } => {
            visit_expr_mut(iterable, f);
            for s in body {
                visit_stmt_exprs_mut(s, f);
            }
        }
        JavaStmt::Switch { expr, cases, .. } => {
            visit_expr_mut(expr, f);
            for c in cases {
                for l in &mut c.labels {
                    visit_expr_mut(l, f);
                }
                for s in &mut c.body {
                    visit_stmt_exprs_mut(s, f);
                }
            }
        }
        JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        } => {
            for r in resources {
                visit_expr_mut(&mut r.init, f);
            }
            for s in body {
                visit_stmt_exprs_mut(s, f);
            }
            for c in catches {
                for s in &mut c.body {
                    visit_stmt_exprs_mut(s, f);
                }
            }
            for s in finally {
                visit_stmt_exprs_mut(s, f);
            }
        }
        JavaStmt::Synchronized { lock, body } => {
            visit_expr_mut(lock, f);
            for s in body {
                visit_stmt_exprs_mut(s, f);
            }
        }
        JavaStmt::Assert { cond, message } => {
            visit_expr_mut(cond, f);
            if let Some(m) = message {
                visit_expr_mut(m, f);
            }
        }
    }
}

fn visit_expr_mut(expr: &mut JavaExpr, f: &mut impl FnMut(&mut JavaExpr)) {
    match expr {
        JavaExpr::Lit(_)
        | JavaExpr::Local(_)
        | JavaExpr::This
        | JavaExpr::Super
        | JavaExpr::RawComment(_) => {}
        JavaExpr::Field { receiver, .. } => {
            if let Some(r) = receiver {
                visit_expr_mut(r, f);
            }
        }
        JavaExpr::ArrayAccess { array, index } => {
            visit_expr_mut(array, f);
            visit_expr_mut(index, f);
        }
        JavaExpr::ArrayLength(a) => visit_expr_mut(a, f),
        JavaExpr::New { args, .. } => {
            for a in args {
                visit_expr_mut(a, f);
            }
        }
        JavaExpr::NewArray { size, .. } => visit_expr_mut(size, f),
        JavaExpr::ArrayInit { elements, .. } => {
            for e in elements {
                visit_expr_mut(e, f);
            }
        }
        JavaExpr::Invoke { receiver, args, .. } => {
            if let Some(r) = receiver {
                visit_expr_mut(r, f);
            }
            for a in args {
                visit_expr_mut(a, f);
            }
        }
        JavaExpr::Cast { expr: inner, .. }
        | JavaExpr::InstanceOf { expr: inner, .. }
        | JavaExpr::Unary { expr: inner, .. } => visit_expr_mut(inner, f),
        JavaExpr::Binary { lhs, rhs, .. } => {
            visit_expr_mut(lhs, f);
            visit_expr_mut(rhs, f);
        }
        JavaExpr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            visit_expr_mut(cond, f);
            visit_expr_mut(then_expr, f);
            visit_expr_mut(else_expr, f);
        }
        JavaExpr::Assign { target, value, .. } => {
            visit_expr_mut(target, f);
            visit_expr_mut(value, f);
        }
        JavaExpr::Lambda { body, .. } => match body {
            LambdaBody::Expr(e) => visit_expr_mut(e, f),
            LambdaBody::Block(ss) => {
                for s in ss {
                    visit_stmt_exprs_mut(s, f);
                }
            }
        },
        JavaExpr::MethodRef { receiver, .. } => {
            if let Some(r) = receiver {
                visit_expr_mut(r, f);
            }
        }
    }
    f(expr);
}

fn declare_locals(
    stmts: &mut Vec<JavaStmt>,
    typed: &TypedSsaFunc,
    hierarchy: &TypeHierarchy,
    param_names: &BTreeSet<String>,
    is_constructor: bool,
) {
    let mut already_declared: BTreeSet<String> = param_names.clone();
    already_declared.insert("this".to_string());
    already_declared.insert("super".to_string());
    already_declared.insert("__state".to_string());

    let mut used_locals: BTreeSet<String> = BTreeSet::new();
    for s in stmts.iter() {
        collect_declared_and_assigned(s, &mut already_declared, &mut used_locals);
    }

    let mut name_types: BTreeMap<String, dexutils_ir::IrType> = BTreeMap::new();
    for (id, _) in typed.ssa.vars.iter() {
        let name = ssa_var_name(typed, id);
        if let Some(ty) = typed.types.get(&id) {
            name_types
                .entry(name)
                .and_modify(|cur| *cur = cur.join(ty, hierarchy))
                .or_insert_with(|| ty.clone());
        }
    }

    let mut decls: Vec<JavaStmt> = Vec::new();
    for name in used_locals {
        if already_declared.contains(&name) {
            continue;
        }
        let ty = name_types
            .get(&name)
            .map(JavaType::from_ir_type)
            .unwrap_or_else(|| JavaType::Class {
                descriptor: OBJECT_DESC.to_string(),
                type_args: Vec::new(),
            });
        let ty = if ty == JavaType::Void {
            JavaType::Class {
                descriptor: OBJECT_DESC.to_string(),
                type_args: Vec::new(),
            }
        } else {
            ty
        };
        let init = Some(default_expr_for_type(&ty));
        decls.push(JavaStmt::VarDecl {
            ty,
            name,
            is_final: false,
            init,
        });
    }

    if decls.is_empty() {
        return;
    }

    let insert_at = if is_constructor
        && matches!(
            stmts.first(),
            Some(JavaStmt::Expr(JavaExpr::Invoke { name, .. })) if name == "super" || name == "this"
        ) {
        1
    } else {
        0
    };

    let tail = stmts.split_off(insert_at);
    stmts.extend(decls);
    stmts.extend(tail);
}

fn collect_declared_and_assigned(
    stmt: &JavaStmt,
    declared: &mut BTreeSet<String>,
    assigned: &mut BTreeSet<String>,
) {
    match stmt {
        JavaStmt::Empty | JavaStmt::Comment(_) | JavaStmt::Break(_) | JavaStmt::Continue(_) => {}
        JavaStmt::VarDecl { name, init, .. } => {
            declared.insert(name.clone());
            if let Some(e) = init {
                collect_assigned_in_expr(e, assigned);
            }
        }
        JavaStmt::Expr(e) | JavaStmt::Throw(e) => collect_assigned_in_expr(e, assigned),
        JavaStmt::Return(Some(e)) => collect_assigned_in_expr(e, assigned),
        JavaStmt::Return(None) => {}
        JavaStmt::Block { stmts, .. } => {
            for s in stmts {
                collect_declared_and_assigned(s, declared, assigned);
            }
        }
        JavaStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            collect_assigned_in_expr(cond, assigned);
            for s in then_body {
                collect_declared_and_assigned(s, declared, assigned);
            }
            for s in else_body {
                collect_declared_and_assigned(s, declared, assigned);
            }
        }
        JavaStmt::While { cond, body, .. } | JavaStmt::DoWhile { body, cond, .. } => {
            collect_assigned_in_expr(cond, assigned);
            for s in body {
                collect_declared_and_assigned(s, declared, assigned);
            }
        }
        JavaStmt::For {
            init,
            cond,
            step,
            body,
            ..
        } => {
            for s in init {
                collect_declared_and_assigned(s, declared, assigned);
            }
            if let Some(c) = cond {
                collect_assigned_in_expr(c, assigned);
            }
            for e in step {
                collect_assigned_in_expr(e, assigned);
            }
            for s in body {
                collect_declared_and_assigned(s, declared, assigned);
            }
        }
        JavaStmt::ForEach {
            name,
            iterable,
            body,
            ..
        } => {
            declared.insert(name.clone());
            collect_assigned_in_expr(iterable, assigned);
            for s in body {
                collect_declared_and_assigned(s, declared, assigned);
            }
        }
        JavaStmt::Switch { expr, cases, .. } => {
            collect_assigned_in_expr(expr, assigned);
            for c in cases {
                for l in &c.labels {
                    collect_assigned_in_expr(l, assigned);
                }
                for s in &c.body {
                    collect_declared_and_assigned(s, declared, assigned);
                }
            }
        }
        JavaStmt::Try {
            resources,
            body,
            catches,
            finally,
        } => {
            for r in resources {
                declared.insert(r.name.clone());
                collect_assigned_in_expr(&r.init, assigned);
            }
            for s in body {
                collect_declared_and_assigned(s, declared, assigned);
            }
            for c in catches {
                let newly_inserted = declared.insert(c.var_name.clone());
                for s in &c.body {
                    collect_declared_and_assigned(s, declared, assigned);
                }
                if newly_inserted {
                    declared.remove(&c.var_name);
                }
            }
            for s in finally {
                collect_declared_and_assigned(s, declared, assigned);
            }
        }
        JavaStmt::Synchronized { lock, body } => {
            collect_assigned_in_expr(lock, assigned);
            for s in body {
                collect_declared_and_assigned(s, declared, assigned);
            }
        }
        JavaStmt::Assert { cond, message } => {
            collect_assigned_in_expr(cond, assigned);
            if let Some(m) = message {
                collect_assigned_in_expr(m, assigned);
            }
        }
    }
}

fn collect_assigned_in_expr(expr: &JavaExpr, assigned: &mut BTreeSet<String>) {
    match expr {
        JavaExpr::Assign { target, value, .. } => {
            if let JavaExpr::Local(name) = target.as_ref() {
                assigned.insert(name.clone());
            } else {
                collect_assigned_in_expr(target, assigned);
            }
            collect_assigned_in_expr(value, assigned);
        }
        JavaExpr::Field { receiver, .. } => {
            if let Some(r) = receiver {
                collect_assigned_in_expr(r, assigned);
            }
        }
        JavaExpr::ArrayAccess { array, index } => {
            collect_assigned_in_expr(array, assigned);
            collect_assigned_in_expr(index, assigned);
        }
        JavaExpr::ArrayLength(a) | JavaExpr::NewArray { size: a, .. } => {
            collect_assigned_in_expr(a, assigned);
        }
        JavaExpr::New { args, .. } => {
            for a in args {
                collect_assigned_in_expr(a, assigned);
            }
        }
        JavaExpr::ArrayInit { elements, .. } => {
            for e in elements {
                collect_assigned_in_expr(e, assigned);
            }
        }
        JavaExpr::Invoke { receiver, args, .. } => {
            if let Some(r) = receiver {
                collect_assigned_in_expr(r, assigned);
            }
            for a in args {
                collect_assigned_in_expr(a, assigned);
            }
        }
        JavaExpr::Cast { expr: inner, .. }
        | JavaExpr::InstanceOf { expr: inner, .. }
        | JavaExpr::Unary { expr: inner, .. } => collect_assigned_in_expr(inner, assigned),
        JavaExpr::Binary { lhs, rhs, .. } => {
            collect_assigned_in_expr(lhs, assigned);
            collect_assigned_in_expr(rhs, assigned);
        }
        JavaExpr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_assigned_in_expr(cond, assigned);
            collect_assigned_in_expr(then_expr, assigned);
            collect_assigned_in_expr(else_expr, assigned);
        }
        JavaExpr::MethodRef { receiver, .. } => {
            if let Some(r) = receiver {
                collect_assigned_in_expr(r, assigned);
            }
        }
        JavaExpr::Lit(_)
        | JavaExpr::Local(_)
        | JavaExpr::This
        | JavaExpr::Super
        | JavaExpr::RawComment(_)
        | JavaExpr::Lambda { .. } => {}
    }
}

fn unqualify_own_static_writes(stmts: &mut [JavaStmt], owner_desc: &str) {
    for stmt in stmts {
        visit_stmt_exprs_mut(stmt, &mut |expr| {
            if let JavaExpr::Assign { target, .. } = expr
                && let JavaExpr::Field {
                    receiver: None,
                    owner: JavaType::Class { descriptor, .. },
                    name,
                } = target.as_ref()
                && descriptor == owner_desc
            {
                let bare = name.clone();
                **target = JavaExpr::Local(bare);
            }
        });
    }
}

fn unwrap_synchronized_method_body(stmts: &mut Vec<JavaStmt>) {
    // Strip redundant `lock = Owner.class; synchronized (lock) { ... }` wrapper
    // emitted inside methods already carrying the `synchronized` modifier.
    let start_idx = if matches!(
        stmts.first(),
        Some(JavaStmt::Expr(JavaExpr::Assign { target, value, .. }))
            if matches!(target.as_ref(), JavaExpr::Local(_))
                && matches!(value.as_ref(), JavaExpr::Lit(Literal::Class(_)) | JavaExpr::This)
    ) {
        1
    } else {
        0
    };
    if stmts.len() == start_idx + 1
        && matches!(stmts.get(start_idx), Some(JavaStmt::Synchronized { .. }))
        && let Some(JavaStmt::Synchronized { body, .. }) = stmts.pop()
    {
        if start_idx == 1 {
            stmts.pop();
        }
        stmts.extend(body);
    }
    strip_this_monitor_markers(stmts);
}

fn strip_this_monitor_markers(stmts: &mut Vec<JavaStmt>) {
    use crate::expr_fold::{MONITOR_ENTER_MARKER, MONITOR_EXIT_MARKER};
    stmts.retain(|s| {
        !matches!(
            s,
            JavaStmt::Expr(JavaExpr::Invoke {
                receiver: None,
                owner: None,
                name,
                args,
                is_super: false,
            }) if (name == MONITOR_ENTER_MARKER || name == MONITOR_EXIT_MARKER)
                && args.len() == 1
                && matches!(args[0], JavaExpr::This)
        )
    });
    for s in stmts.iter_mut() {
        match s {
            JavaStmt::Block { stmts: inner, .. }
            | JavaStmt::While { body: inner, .. }
            | JavaStmt::DoWhile { body: inner, .. }
            | JavaStmt::ForEach { body: inner, .. }
            | JavaStmt::Synchronized { body: inner, .. } => strip_this_monitor_markers(inner),
            JavaStmt::If {
                then_body,
                else_body,
                ..
            } => {
                strip_this_monitor_markers(then_body);
                strip_this_monitor_markers(else_body);
            }
            JavaStmt::For { init, body, .. } => {
                strip_this_monitor_markers(init);
                strip_this_monitor_markers(body);
            }
            JavaStmt::Switch { cases, .. } => {
                for c in cases {
                    strip_this_monitor_markers(&mut c.body);
                }
            }
            JavaStmt::Try {
                body,
                catches,
                finally,
                ..
            } => {
                strip_this_monitor_markers(body);
                for c in catches {
                    strip_this_monitor_markers(&mut c.body);
                }
                strip_this_monitor_markers(finally);
            }
            _ => {}
        }
    }
}

fn dedup_catch_vars(stmts: &mut [JavaStmt]) {
    let mut in_scope = BTreeSet::new();
    let mut counter = 0usize;
    dedup_catch_vars_inner(stmts, &mut in_scope, &mut counter);
}

fn dedup_catch_vars_inner(
    stmts: &mut [JavaStmt],
    in_scope: &mut BTreeSet<String>,
    counter: &mut usize,
) {
    for stmt in stmts {
        match stmt {
            JavaStmt::VarDecl { name, .. } => {
                in_scope.insert(name.clone());
            }
            JavaStmt::Block { stmts, .. } | JavaStmt::Synchronized { body: stmts, .. } => {
                dedup_catch_vars_inner(stmts, in_scope, counter);
            }
            JavaStmt::If {
                then_body,
                else_body,
                ..
            } => {
                dedup_catch_vars_inner(then_body, in_scope, counter);
                dedup_catch_vars_inner(else_body, in_scope, counter);
            }
            JavaStmt::While { body, .. }
            | JavaStmt::DoWhile { body, .. }
            | JavaStmt::For { body, .. }
            | JavaStmt::ForEach { body, .. } => {
                dedup_catch_vars_inner(body, in_scope, counter);
            }
            JavaStmt::Switch { cases, .. } => {
                for c in cases {
                    dedup_catch_vars_inner(&mut c.body, in_scope, counter);
                }
            }
            JavaStmt::Try {
                body,
                catches,
                finally,
                ..
            } => {
                dedup_catch_vars_inner(body, in_scope, counter);
                for c in catches {
                    let orig = c.var_name.clone();
                    let inserted = if in_scope.contains(&orig) {
                        *counter += 1;
                        let renamed = format!("{orig}_{}", *counter);
                        c.var_name = renamed.clone();
                        for s in &mut c.body {
                            visit_stmt_exprs_mut(s, &mut |e| {
                                if matches!(e, JavaExpr::Local(n) if n == &orig) {
                                    *e = JavaExpr::Local(renamed.clone());
                                }
                            });
                        }
                        renamed
                    } else {
                        orig
                    };
                    in_scope.insert(inserted.clone());
                    dedup_catch_vars_inner(&mut c.body, in_scope, counter);
                    in_scope.remove(&inserted);
                }
                dedup_catch_vars_inner(finally, in_scope, counter);
            }
            _ => {}
        }
    }
}

fn default_expr_for_type(ty: &JavaType) -> JavaExpr {
    match ty {
        JavaType::Boolean => JavaExpr::Lit(Literal::Boolean(false)),
        JavaType::Byte => JavaExpr::Lit(Literal::Byte(0)),
        JavaType::Short => JavaExpr::Lit(Literal::Short(0)),
        JavaType::Char => JavaExpr::Lit(Literal::Char(0)),
        JavaType::Int => JavaExpr::Lit(Literal::Int(0)),
        JavaType::Long => JavaExpr::Lit(Literal::Long(0)),
        JavaType::Float => JavaExpr::Lit(Literal::FloatBits(0)),
        JavaType::Double => JavaExpr::Lit(Literal::DoubleBits(0)),
        JavaType::Class { .. } | JavaType::Array(_) | JavaType::TypeVar(_) | JavaType::Void => {
            JavaExpr::Lit(Literal::Null)
        }
    }
}

const RETHROW_HELPER_NAME: &str = "__rethrow";

fn rewrite_dispatcher_throwable_rethrows(body: &mut [JavaStmt]) -> bool {
    let has_dispatcher = stmts_have_dispatcher(body);
    let mut throwable_locals: BTreeSet<String> = BTreeSet::new();
    for stmt in body.iter() {
        if let JavaStmt::VarDecl {
            ty: JavaType::Class { descriptor, .. },
            name,
            ..
        } = stmt
            && descriptor == "Ljava/lang/Throwable;"
        {
            throwable_locals.insert(name.clone());
        }
    }
    if !has_dispatcher || throwable_locals.is_empty() {
        return false;
    }
    rewrite_throw_locals_in_stmts(body, &throwable_locals)
}

fn stmts_have_dispatcher(stmts: &[JavaStmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        JavaStmt::While {
            label: Some(l),
            body,
            ..
        } => l == "__dispatch" || stmts_have_dispatcher(body),
        JavaStmt::While { body, .. }
        | JavaStmt::DoWhile { body, .. }
        | JavaStmt::For { body, .. }
        | JavaStmt::ForEach { body, .. }
        | JavaStmt::Synchronized { body, .. }
        | JavaStmt::Block { stmts: body, .. } => stmts_have_dispatcher(body),
        JavaStmt::If {
            then_body,
            else_body,
            ..
        } => stmts_have_dispatcher(then_body) || stmts_have_dispatcher(else_body),
        JavaStmt::Switch { cases, .. } => cases.iter().any(|c| stmts_have_dispatcher(&c.body)),
        JavaStmt::Try {
            body,
            catches,
            finally,
            ..
        } => {
            stmts_have_dispatcher(body)
                || catches.iter().any(|c| stmts_have_dispatcher(&c.body))
                || stmts_have_dispatcher(finally)
        }
        _ => false,
    })
}

fn rewrite_throw_locals_in_stmts(
    stmts: &mut [JavaStmt],
    throwable_locals: &BTreeSet<String>,
) -> bool {
    let mut changed = false;
    for stmt in stmts {
        match stmt {
            JavaStmt::Throw(expr) => {
                if let JavaExpr::Local(n) = expr
                    && throwable_locals.contains(n)
                {
                    let arg = std::mem::replace(expr, JavaExpr::Lit(Literal::Null));
                    *expr = JavaExpr::Invoke {
                        receiver: None,
                        owner: None,
                        name: RETHROW_HELPER_NAME.to_string(),
                        args: vec![arg],
                        is_super: false,
                    };
                    changed = true;
                }
            }
            JavaStmt::Block { stmts: inner, .. }
            | JavaStmt::While { body: inner, .. }
            | JavaStmt::DoWhile { body: inner, .. }
            | JavaStmt::ForEach { body: inner, .. }
            | JavaStmt::Synchronized { body: inner, .. } => {
                changed |= rewrite_throw_locals_in_stmts(inner, throwable_locals);
            }
            JavaStmt::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= rewrite_throw_locals_in_stmts(then_body, throwable_locals);
                changed |= rewrite_throw_locals_in_stmts(else_body, throwable_locals);
            }
            JavaStmt::For { init, body, .. } => {
                changed |= rewrite_throw_locals_in_stmts(init, throwable_locals);
                changed |= rewrite_throw_locals_in_stmts(body, throwable_locals);
            }
            JavaStmt::Switch { cases, .. } => {
                for c in cases {
                    changed |= rewrite_throw_locals_in_stmts(&mut c.body, throwable_locals);
                }
            }
            JavaStmt::Try {
                body,
                catches,
                finally,
                ..
            } => {
                changed |= rewrite_throw_locals_in_stmts(body, throwable_locals);
                for c in catches {
                    changed |= rewrite_throw_locals_in_stmts(&mut c.body, throwable_locals);
                }
                changed |= rewrite_throw_locals_in_stmts(finally, throwable_locals);
            }
            _ => {}
        }
    }
    changed
}

fn build_rethrow_helper() -> JavaMethod {
    JavaMethod {
        kind: MethodKind::Regular,
        modifiers: JavaModifiers {
            visibility: Some("private"),
            is_static: true,
            ..Default::default()
        },
        annotations: vec![JavaAnnotation {
            type_desc: "Ljava/lang/SuppressWarnings;".to_string(),
            elements: vec![(
                "value".to_string(),
                JavaExpr::Lit(Literal::String(
                    dexutils_dex::mutf8::Mutf8String::from_str_lossy("unchecked"),
                )),
            )],
        }],
        type_params: vec!["E extends Throwable".to_string()],
        return_type: JavaType::from_descriptor("Ljava/lang/RuntimeException;"),
        name: RETHROW_HELPER_NAME.to_string(),
        params: vec![JavaParam {
            ty: JavaType::from_descriptor("Ljava/lang/Throwable;"),
            name: "t".to_string(),
            is_final: false,
            is_varargs: false,
            annotations: Vec::new(),
        }],
        throws: vec![JavaType::TypeVar("E".to_string())],
        body: Some(vec![JavaStmt::Throw(JavaExpr::Cast {
            ty: JavaType::TypeVar("E".to_string()),
            expr: Box::new(JavaExpr::Local("t".to_string())),
        })]),
        comments: Vec::new(),
        is_override: false,
    }
}
