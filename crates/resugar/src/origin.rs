//! Class- and relationship-based compiler origin classification.
//!
//! Classifies each class using direct structural evidence on the class itself
//! and edges to related classes (supertype, interfaces, enclosing/nested types,
//! annotation holders, field/method references, and call-graph neighbors).
//! Module-level compiler markers are retained only as secondary context and
//! never veto or classify unrelated class clusters on their own.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use dexutils_dex::annotations::AnnotationVisibility;
use dexutils_dex::encoded_value::EncodedValue;
use dexutils_dex::model::{ClassDef, DexModule};
use dexutils_dex::types::{AccessFlags, ClassIdx, MethodIdx};
use dexutils_ir::{CompilerProvenance, SsaOp, TypedSsaFunc};

const RECORD_TAG_DESC: &str = "Lcom/android/tools/r8/RecordTag;";
const LAMBDA_METHOD_ANN_DESC: &str = "Lcom/android/tools/r8/annotations/LambdaMethod;";
const ENCLOSING_CLASS_DESC: &str = "Ldalvik/annotation/EnclosingClass;";
const MEMBER_CLASSES_DESC: &str = "Ldalvik/annotation/MemberClasses;";
const D8_SYNTHETIC_SOURCE: &str = "D8$$SyntheticClass";
const R8_SYNTHETIC_SOURCE: &str = "R8$$SyntheticClass";

/// Kind of structural relationship connecting two classes inside a module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClassRelationKind {
    /// Inheritance (`extends` or `implements`).
    Hierarchy,
    /// Enclosing/member nesting recorded in class annotations.
    Nesting,
    /// Annotation-declared holder relationship (e.g., lambda holder).
    AnnotationHolder,
    /// Field/method bytecode reference or invocation edge.
    MemberRef,
}

/// Direct structural evidence observed on a single class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DirectOriginEvidence {
    /// `source_file` is `"D8$$SyntheticClass"` on an `ACC_SYNTHETIC` class.
    D8SyntheticSource,
    /// `source_file` is `"R8$$SyntheticClass"` on an `ACC_SYNTHETIC` class.
    R8SyntheticSource,
    /// Superclass is `com.android.tools.r8.RecordTag`.
    RecordTagSuperclass,
    /// Class carries `@com.android.tools.r8.annotations.LambdaMethod`.
    LambdaMethodAnnotation {
        /// Referenced holder descriptor, if present.
        holder: Option<String>,
    },
    /// Synthetic final class with an immutable synthetic `int` discriminator field.
    SyntheticClassIdField,
    /// Defines a `static synthetic` forwarding/tag bridge method.
    SyntheticBridge,
}

/// Effective compiler origin classification for a single class cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClassOriginKind {
    /// No compiler-specific structural evidence on this class or its cluster.
    Unknown,
    /// Structural evidence indicates D8 lowering.
    D8,
    /// Structural evidence indicates R8 optimization/lowering.
    R8,
    /// Shared D8/R8 lowering marker without tool-specific separation.
    D8OrR8,
    /// Connected cluster contains both D8-specific and R8-specific direct evidence.
    Mixed,
}

/// Provenance classification and supporting edges for one class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassOrigin {
    /// Classified origin for this class based on direct and related-class evidence.
    pub kind: ClassOriginKind,
    /// Direct evidence observed directly on this class.
    pub direct: Vec<DirectOriginEvidence>,
    /// Related classes whose direct evidence contributed to `kind`.
    pub propagated_from: Vec<(ClassIdx, ClassRelationKind)>,
}

impl ClassOrigin {
    /// Returns `true` if R8-specific evidence applies to this class or its related cluster.
    #[inline]
    pub const fn has_r8_evidence(&self) -> bool {
        matches!(self.kind, ClassOriginKind::R8 | ClassOriginKind::Mixed)
    }

    /// Returns `true` if D8/R8 lowering evidence applies to this class or its related cluster.
    #[inline]
    pub const fn has_d8_or_r8_evidence(&self) -> bool {
        !matches!(self.kind, ClassOriginKind::Unknown)
    }
}

/// Module-wide table of class- and relationship-based compiler origins.
#[derive(Debug, Clone, Default)]
pub struct OriginMap {
    by_class: BTreeMap<ClassIdx, ClassOrigin>,
}

impl OriginMap {
    /// Computes per-class origin classifications across `module` using direct
    /// structural evidence and connected relationship edges.
    pub fn analyze(
        module: &DexModule,
        _module_provenance: &CompilerProvenance,
        typed_methods: &BTreeMap<MethodIdx, TypedSsaFunc>,
    ) -> Self {
        let mut by_desc: BTreeMap<String, ClassIdx> = BTreeMap::new();
        for class in &module.classes {
            if let Ok(desc) = module.type_desc(class.type_idx) {
                by_desc.insert(desc.to_string_lossy(), class.class_def_idx);
            }
        }

        let mut direct_map: BTreeMap<ClassIdx, Vec<DirectOriginEvidence>> = BTreeMap::new();
        let mut adj: BTreeMap<ClassIdx, BTreeSet<(ClassIdx, ClassRelationKind)>> = BTreeMap::new();

        for class in &module.classes {
            let cid = class.class_def_idx;
            adj.entry(cid).or_default();
            let ev = collect_direct_evidence(module, class);

            // Connect hierarchy relationships.
            if let Some(sup_idx) = class.superclass_idx
                && let Ok(sup_desc) = module.type_desc(sup_idx)
                && let Some(&sup_cid) = by_desc.get(&sup_desc.to_string_lossy())
            {
                add_edge(&mut adj, cid, sup_cid, ClassRelationKind::Hierarchy);
            }
            for &iface_idx in &class.interfaces {
                if let Ok(iface_desc) = module.type_desc(iface_idx)
                    && let Some(&iface_cid) = by_desc.get(&iface_desc.to_string_lossy())
                {
                    add_edge(&mut adj, cid, iface_cid, ClassRelationKind::Hierarchy);
                }
            }

            // Connect nesting and annotation holder relationships.
            for item in &class.annotations {
                let Ok(ann_desc_m) = module.type_desc(item.annotation.type_idx) else {
                    continue;
                };
                let ann_desc = ann_desc_m.to_string_lossy();
                if item.visibility == AnnotationVisibility::System
                    && ann_desc == ENCLOSING_CLASS_DESC
                {
                    for elem in &item.annotation.elements {
                        if let EncodedValue::Type(tidx) = elem.value
                            && let Ok(target) = module.type_desc(tidx)
                            && let Some(&target_cid) = by_desc.get(&target.to_string_lossy())
                        {
                            add_edge(&mut adj, cid, target_cid, ClassRelationKind::Nesting);
                        }
                    }
                } else if item.visibility == AnnotationVisibility::System
                    && ann_desc == MEMBER_CLASSES_DESC
                {
                    for elem in &item.annotation.elements {
                        if let EncodedValue::Array(vals) = &elem.value {
                            for v in vals {
                                if let EncodedValue::Type(tidx) = v
                                    && let Ok(target) = module.type_desc(*tidx)
                                    && let Some(&target_cid) =
                                        by_desc.get(&target.to_string_lossy())
                                {
                                    add_edge(&mut adj, cid, target_cid, ClassRelationKind::Nesting);
                                }
                            }
                        }
                    }
                } else if ann_desc == LAMBDA_METHOD_ANN_DESC {
                    for elem in &item.annotation.elements {
                        let Ok(k) = module.string(elem.name_idx) else {
                            continue;
                        };
                        if k.to_string_lossy() == "holder"
                            && let EncodedValue::String(sidx) = elem.value
                            && let Ok(holder) = module.string(sidx)
                            && let Some(&holder_cid) = by_desc.get(&holder.to_string_lossy())
                        {
                            add_edge(
                                &mut adj,
                                cid,
                                holder_cid,
                                ClassRelationKind::AnnotationHolder,
                            );
                        }
                    }
                }
            }

            // Connect field type & bytecode member reference relationships.
            for f in class.static_fields.iter().chain(&class.instance_fields) {
                if let Ok(fref) = module.field(f.field_idx)
                    && let Ok(tdesc) = module.type_desc(fref.type_idx)
                    && let Some(&target_cid) = by_desc.get(&tdesc.to_string_lossy())
                {
                    add_edge(&mut adj, cid, target_cid, ClassRelationKind::MemberRef);
                }
            }
            for m in class.direct_methods.iter().chain(&class.virtual_methods) {
                if let Some(typed) = typed_methods.get(&m.method_idx) {
                    for (_, inst) in typed.ssa.insts.iter() {
                        match &inst.op {
                            SsaOp::Invoke {
                                method: Some(midx), ..
                            } => {
                                if let Ok(mref) = module.method(*midx)
                                    && let Ok(tdesc) = module.type_desc(mref.class_idx)
                                    && let Some(&target_cid) = by_desc.get(&tdesc.to_string_lossy())
                                {
                                    add_edge(
                                        &mut adj,
                                        cid,
                                        target_cid,
                                        ClassRelationKind::MemberRef,
                                    );
                                }
                            }
                            SsaOp::Iget { field_idx, .. }
                            | SsaOp::Iput { field_idx, .. }
                            | SsaOp::Sget { field_idx, .. }
                            | SsaOp::Sput { field_idx, .. } => {
                                if let Ok(fref) = module.field(*field_idx)
                                    && let Ok(tdesc) = module.type_desc(fref.class_idx)
                                    && let Some(&target_cid) = by_desc.get(&tdesc.to_string_lossy())
                                {
                                    add_edge(
                                        &mut adj,
                                        cid,
                                        target_cid,
                                        ClassRelationKind::MemberRef,
                                    );
                                }
                            }
                            SsaOp::NewInstance { type_idx, .. }
                            | SsaOp::ConstClass { type_idx, .. } => {
                                if let Ok(tdesc) = module.type_desc(*type_idx)
                                    && let Some(&target_cid) = by_desc.get(&tdesc.to_string_lossy())
                                {
                                    add_edge(
                                        &mut adj,
                                        cid,
                                        target_cid,
                                        ClassRelationKind::MemberRef,
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }

            direct_map.insert(cid, ev);
        }

        // Compute connected components once in O(V + E) so large framework
        // DEXes do not repeat a full graph traversal per class.
        let mut by_class = BTreeMap::new();
        let mut global_visited: BTreeSet<ClassIdx> = BTreeSet::new();
        for class in &module.classes {
            let root = class.class_def_idx;
            if !global_visited.insert(root) {
                continue;
            }
            let mut component: Vec<ClassIdx> = Vec::new();
            let mut queue: VecDeque<(ClassIdx, Option<ClassRelationKind>)> = VecDeque::new();
            queue.push_back((root, None));

            let mut saw_d8 = false;
            let mut saw_r8 = false;
            let mut saw_shared = false;
            let mut evidence_sources: Vec<(ClassIdx, ClassRelationKind)> = Vec::new();

            while let Some((node, incoming_rel)) = queue.pop_front() {
                component.push(node);
                if let Some(ev) = direct_map.get(&node) {
                    let nd8 = ev.iter().any(is_d8_specific);
                    let nr8 = ev.iter().any(is_r8_specific);
                    let nsh = ev.iter().any(is_shared_d8_r8);
                    if nd8 || nr8 || nsh {
                        saw_d8 |= nd8;
                        saw_r8 |= nr8;
                        saw_shared |= nsh;
                        let rel = incoming_rel.unwrap_or(ClassRelationKind::MemberRef);
                        evidence_sources.push((node, rel));
                    }
                }
                if let Some(neighbors) = adj.get(&node) {
                    for &(n, nrel) in neighbors {
                        if global_visited.insert(n) {
                            queue.push_back((n, Some(nrel)));
                        }
                    }
                }
            }

            let kind = match (saw_d8, saw_r8, saw_shared) {
                (true, true, _) => ClassOriginKind::Mixed,
                (true, false, _) => ClassOriginKind::D8,
                (false, true, _) => ClassOriginKind::R8,
                (false, false, true) => ClassOriginKind::D8OrR8,
                (false, false, false) => ClassOriginKind::Unknown,
            };

            for cid in component {
                let direct = direct_map.remove(&cid).unwrap_or_default();
                let propagated_from: Vec<(ClassIdx, ClassRelationKind)> = evidence_sources
                    .iter()
                    .filter(|(src, _)| *src != cid)
                    .copied()
                    .collect();
                by_class.insert(
                    cid,
                    ClassOrigin {
                        kind,
                        direct,
                        propagated_from,
                    },
                );
            }
        }

        Self { by_class }
    }

    /// Returns the classified origin for `class_idx`, if analyzed.
    #[inline]
    pub fn get(&self, class_idx: ClassIdx) -> Option<&ClassOrigin> {
        self.by_class.get(&class_idx)
    }

    /// Returns `true` if `class_idx` or its related cluster has R8-specific evidence.
    #[inline]
    pub fn has_r8_evidence(&self, class_idx: ClassIdx) -> bool {
        self.by_class
            .get(&class_idx)
            .is_some_and(ClassOrigin::has_r8_evidence)
    }

    /// Returns `true` if any class cluster in the module carries R8-specific evidence.
    pub fn any_r8_evidence(&self) -> bool {
        self.by_class.values().any(ClassOrigin::has_r8_evidence)
    }
}

fn add_edge(
    adj: &mut BTreeMap<ClassIdx, BTreeSet<(ClassIdx, ClassRelationKind)>>,
    a: ClassIdx,
    b: ClassIdx,
    kind: ClassRelationKind,
) {
    if a == b {
        return;
    }
    adj.entry(a).or_default().insert((b, kind));
    adj.entry(b).or_default().insert((a, kind));
}

fn is_d8_specific(ev: &DirectOriginEvidence) -> bool {
    matches!(ev, DirectOriginEvidence::D8SyntheticSource)
}

fn is_r8_specific(ev: &DirectOriginEvidence) -> bool {
    matches!(ev, DirectOriginEvidence::R8SyntheticSource)
}

fn is_shared_d8_r8(ev: &DirectOriginEvidence) -> bool {
    matches!(
        ev,
        DirectOriginEvidence::RecordTagSuperclass
            | DirectOriginEvidence::LambdaMethodAnnotation { .. }
            | DirectOriginEvidence::SyntheticClassIdField
    )
}

fn collect_direct_evidence(module: &DexModule, class: &ClassDef) -> Vec<DirectOriginEvidence> {
    let mut ev = Vec::new();
    let is_synth = class.access_flags.contains(AccessFlags::SYNTHETIC);

    if is_synth
        && let Some(sf_idx) = class.source_file_idx
        && let Ok(sf) = module.string(sf_idx)
    {
        match sf.to_string_lossy().as_str() {
            D8_SYNTHETIC_SOURCE => ev.push(DirectOriginEvidence::D8SyntheticSource),
            R8_SYNTHETIC_SOURCE => ev.push(DirectOriginEvidence::R8SyntheticSource),
            _ => {}
        }
    }

    if let Some(sup_idx) = class.superclass_idx
        && let Ok(sup_desc) = module.type_desc(sup_idx)
        && sup_desc.to_string_lossy() == RECORD_TAG_DESC
    {
        ev.push(DirectOriginEvidence::RecordTagSuperclass);
    }

    for item in &class.annotations {
        if let Ok(desc) = module.type_desc(item.annotation.type_idx)
            && desc.to_string_lossy() == LAMBDA_METHOD_ANN_DESC
        {
            let mut holder = None;
            for elem in &item.annotation.elements {
                if let Ok(k) = module.string(elem.name_idx)
                    && k.to_string_lossy() == "holder"
                    && let EncodedValue::String(sidx) = elem.value
                    && let Ok(h) = module.string(sidx)
                {
                    holder = Some(h.to_string_lossy());
                }
            }
            ev.push(DirectOriginEvidence::LambdaMethodAnnotation { holder });
        }
    }

    if is_synth
        && class.access_flags.is_final()
        && class.instance_fields.iter().any(|f| {
            f.access_flags
                .contains(AccessFlags::FINAL | AccessFlags::SYNTHETIC)
                && module
                    .field(f.field_idx)
                    .ok()
                    .and_then(|fr| module.type_desc(fr.type_idx).ok())
                    .is_some_and(|t| t.to_string_lossy() == "I")
        })
    {
        ev.push(DirectOriginEvidence::SyntheticClassIdField);
    }

    if class.direct_methods.iter().any(|m| {
        m.access_flags
            .contains(AccessFlags::STATIC | AccessFlags::SYNTHETIC)
    }) {
        ev.push(DirectOriginEvidence::SyntheticBridge);
    }

    ev
}

#[cfg(test)]
mod tests {
    use super::*;
    use dexutils_dex::model::{DexProvenance, FieldRef, ProtoDef};
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::{FieldIdx, ProtoIdx, StringIdx, TypeIdx};
    use dexutils_dex::version::DexVersion;

    fn mk_module() -> DexModule {
        DexModule {
            provenance: DexProvenance {
                version: DexVersion::V039,
                endian: Endian::Little,
                entry_index: 0,
                header_offset: 0,
                file_size: 112,
                container_size: 112,
                checksum_valid: Some(true),
                signature_valid: Some(true),
                map_item_count: 0,
            },
            strings: vec![
                Mutf8String::from_str_lossy("La/R8Synth;"),
                Mutf8String::from_str_lossy("La/R8Host;"),
                Mutf8String::from_str_lossy("Lb/D8Synth;"),
                Mutf8String::from_str_lossy("Lb/D8Host;"),
                Mutf8String::from_str_lossy("R8$$SyntheticClass"),
                Mutf8String::from_str_lossy("D8$$SyntheticClass"),
                Mutf8String::from_str_lossy("Ljava/lang/Object;"),
                Mutf8String::from_str_lossy("host"),
                Mutf8String::from_str_lossy("()V"),
            ],
            types: vec![
                StringIdx(0),
                StringIdx(1),
                StringIdx(2),
                StringIdx(3),
                StringIdx(6),
            ],
            protos: vec![ProtoDef {
                shorty_idx: StringIdx(8),
                return_type_idx: TypeIdx(4),
                parameters: vec![],
            }],
            fields: vec![
                FieldRef {
                    class_idx: TypeIdx(0),
                    type_idx: TypeIdx(1),
                    name_idx: StringIdx(7),
                },
                FieldRef {
                    class_idx: TypeIdx(2),
                    type_idx: TypeIdx(3),
                    name_idx: StringIdx(7),
                },
            ],
            methods: vec![],
            call_sites: vec![],
            method_handles: vec![],
            classes: vec![
                ClassDef {
                    class_def_idx: ClassIdx(0),
                    type_idx: TypeIdx(0),
                    access_flags: AccessFlags(AccessFlags::PUBLIC | AccessFlags::SYNTHETIC),
                    superclass_idx: Some(TypeIdx(4)),
                    interfaces: vec![],
                    source_file_idx: Some(StringIdx(4)),
                    annotations: vec![],
                    static_fields: vec![],
                    instance_fields: vec![dexutils_dex::model::FieldDef {
                        field_idx: FieldIdx(0),
                        access_flags: AccessFlags(AccessFlags::FINAL),
                        hiddenapi: None,
                        initial_value: None,
                        annotations: vec![],
                    }],
                    direct_methods: vec![],
                    virtual_methods: vec![],
                },
                ClassDef {
                    class_def_idx: ClassIdx(1),
                    type_idx: TypeIdx(1),
                    access_flags: AccessFlags(AccessFlags::PUBLIC),
                    superclass_idx: Some(TypeIdx(4)),
                    interfaces: vec![],
                    source_file_idx: None,
                    annotations: vec![],
                    static_fields: vec![],
                    instance_fields: vec![],
                    direct_methods: vec![],
                    virtual_methods: vec![],
                },
                ClassDef {
                    class_def_idx: ClassIdx(2),
                    type_idx: TypeIdx(2),
                    access_flags: AccessFlags(AccessFlags::PUBLIC | AccessFlags::SYNTHETIC),
                    superclass_idx: Some(TypeIdx(4)),
                    interfaces: vec![],
                    source_file_idx: Some(StringIdx(5)),
                    annotations: vec![],
                    static_fields: vec![],
                    instance_fields: vec![dexutils_dex::model::FieldDef {
                        field_idx: FieldIdx(1),
                        access_flags: AccessFlags(AccessFlags::FINAL),
                        hiddenapi: None,
                        initial_value: None,
                        annotations: vec![],
                    }],
                    direct_methods: vec![],
                    virtual_methods: vec![],
                },
                ClassDef {
                    class_def_idx: ClassIdx(3),
                    type_idx: TypeIdx(3),
                    access_flags: AccessFlags(AccessFlags::PUBLIC),
                    superclass_idx: Some(TypeIdx(4)),
                    interfaces: vec![],
                    source_file_idx: None,
                    annotations: vec![],
                    static_fields: vec![],
                    instance_fields: vec![],
                    direct_methods: vec![],
                    virtual_methods: vec![],
                },
            ],
            has_hiddenapi_section: false,
            warnings: vec![],
        }
    }

    #[test]
    fn isolates_r8_and_d8_clusters_by_relationship() {
        let _ = ProtoIdx(0);
        let module = mk_module();
        let prov = CompilerProvenance::from_module(&module);
        let origins = OriginMap::analyze(&module, &prov, &BTreeMap::new());

        assert_eq!(
            origins.get(ClassIdx(0)).map(|o| o.kind),
            Some(ClassOriginKind::R8)
        );
        assert_eq!(
            origins.get(ClassIdx(1)).map(|o| o.kind),
            Some(ClassOriginKind::R8)
        );
        assert_eq!(
            origins.get(ClassIdx(2)).map(|o| o.kind),
            Some(ClassOriginKind::D8)
        );
        assert_eq!(
            origins.get(ClassIdx(3)).map(|o| o.kind),
            Some(ClassOriginKind::D8)
        );
        assert!(origins.has_r8_evidence(ClassIdx(1)));
        assert!(!origins.has_r8_evidence(ClassIdx(3)));
    }
}
