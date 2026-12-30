//! Class-level `.smali` writer.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use dexutils_dex::annotations::AnnotationItem;
use dexutils_dex::error::DexResult;
use dexutils_dex::instruction::{InstructionKind, RefOperand};
use dexutils_dex::model::{ClassDef, DexModule, FieldDef, MethodDef};
use dexutils_dex::types::{AccessFlags, TypeIdx};

use crate::accessor::SyntheticAccessorResolver;
use crate::escape::{write_quoted_string, write_simple_name, write_type_descriptor_quoted};
use crate::format::{
    FlagTarget, write_access_and_hiddenapi_flags, write_annotation_item, write_encoded_value,
};
use crate::method_item::write_method_body_with_resolver;
use crate::options::SmaliOptions;

const OPCODE_SPUT_FIRST: u8 = 0x67;
const OPCODE_SPUT_LAST: u8 = 0x6d;

/// Renders a single [`ClassDef`] from `module` as UTF-8 smali source text.
pub fn write_class(
    module: &DexModule,
    class: &ClassDef,
    options: &SmaliOptions,
) -> DexResult<String> {
    let resolver = options
        .accessor_comments
        .then(|| SyntheticAccessorResolver::new(module));
    write_class_with_resolver(module, class, options, resolver.as_ref())
}

/// Renders a single [`ClassDef`] using an optional pre-built [`SyntheticAccessorResolver`].
pub fn write_class_with_resolver(
    module: &DexModule,
    class: &ClassDef,
    options: &SmaliOptions,
    accessor_resolver: Option<&SyntheticAccessorResolver<'_>>,
) -> DexResult<String> {
    let mut out = String::new();
    let implicit_class = if options.implicit_references {
        Some(class.type_idx)
    } else {
        None
    };

    // 1. `.class` header
    out.push_str(".class ");
    write_access_and_hiddenapi_flags(&mut out, class.access_flags, None, FlagTarget::Class);
    write_type_descriptor_quoted(&mut out, module.type_desc(class.type_idx)?);
    out.push('\n');

    // 2. `.super`
    if let Some(super_idx) = class.superclass_idx {
        out.push_str(".super ");
        write_type_descriptor_quoted(&mut out, module.type_desc(super_idx)?);
        out.push('\n');
    }

    // 3. `.source`
    if let Some(source_idx) = class.source_file_idx {
        out.push_str(".source ");
        write_quoted_string(&mut out, module.string(source_idx)?);
        out.push('\n');
    }

    // 4. `# interfaces`
    if !class.interfaces.is_empty() {
        out.push_str("\n# interfaces\n");
        for &iface_idx in &class.interfaces {
            out.push_str(".implements ");
            write_type_descriptor_quoted(&mut out, module.type_desc(iface_idx)?);
            out.push('\n');
        }
    }

    // 5. `# annotations`
    if !class.annotations.is_empty() {
        out.push_str("\n\n# annotations\n");
        write_annotations(&mut out, module, &class.annotations, 0, implicit_class)?;
    }

    let clinit_fields = find_fields_set_in_clinit(module, class);

    // 6. `# static fields`
    if !class.static_fields.is_empty() {
        out.push_str("\n\n# static fields");
        for field in &class.static_fields {
            out.push('\n');
            let key = field_short_key(module, field)?;
            let set_in_clinit = clinit_fields.contains(&key);
            write_field(&mut out, module, field, set_in_clinit, implicit_class)?;
        }
    }

    // 7. `# instance fields`
    if !class.instance_fields.is_empty() {
        out.push_str("\n\n# instance fields");
        for field in &class.instance_fields {
            out.push('\n');
            write_field(&mut out, module, field, false, implicit_class)?;
        }
    }

    // 8. `# direct methods`
    if !class.direct_methods.is_empty() {
        out.push_str("\n\n# direct methods");
        for method in &class.direct_methods {
            out.push('\n');
            write_method(
                &mut out,
                module,
                class.type_idx,
                method,
                options,
                implicit_class,
                accessor_resolver,
            )?;
        }
    }

    // 9. `# virtual methods`
    if !class.virtual_methods.is_empty() {
        out.push_str("\n\n# virtual methods");
        for method in &class.virtual_methods {
            out.push('\n');
            write_method(
                &mut out,
                module,
                class.type_idx,
                method,
                options,
                implicit_class,
                accessor_resolver,
            )?;
        }
    }

    Ok(out)
}

fn field_short_key(module: &DexModule, field: &FieldDef) -> DexResult<(String, String)> {
    let field_ref = module.field(field.field_idx)?;
    Ok((
        module.string(field_ref.name_idx)?.to_string_lossy(),
        module.type_desc(field_ref.type_idx)?.to_string_lossy(),
    ))
}

fn find_fields_set_in_clinit(module: &DexModule, class: &ClassDef) -> BTreeSet<(String, String)> {
    let mut set = BTreeSet::new();
    for method in &class.direct_methods {
        let Ok(method_ref) = module.method(method.method_idx) else {
            continue;
        };
        let Ok(name) = module.string(method_ref.name_idx) else {
            continue;
        };
        if name.to_string_lossy() != "<clinit>" {
            continue;
        }
        let Some(body) = &method.body else {
            continue;
        };
        for insn in &body.instructions {
            if let InstructionKind::Op {
                opcode,
                reference: Some(RefOperand::Field(field_idx)),
                ..
            } = insn.kind
                && (OPCODE_SPUT_FIRST..=OPCODE_SPUT_LAST).contains(&opcode)
                && let Ok(fref) = module.field(field_idx)
                && fref.class_idx == class.type_idx
                && let (Ok(fname), Ok(ftype)) = (
                    module.string(fref.name_idx),
                    module.type_desc(fref.type_idx),
                )
            {
                set.insert((fname.to_string_lossy(), ftype.to_string_lossy()));
            }
        }
    }
    set
}

fn write_annotations(
    out: &mut String,
    module: &DexModule,
    annotations: &[AnnotationItem],
    indent: usize,
    implicit_class: Option<TypeIdx>,
) -> DexResult<()> {
    for (idx, ann) in annotations.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        write_annotation_item(out, module, ann, indent, implicit_class)?;
    }
    Ok(())
}

fn write_field(
    out: &mut String,
    module: &DexModule,
    field: &FieldDef,
    set_in_static_constructor: bool,
    implicit_class: Option<TypeIdx>,
) -> DexResult<()> {
    let mut initial_value = field.initial_value.as_ref();
    if set_in_static_constructor
        && field.access_flags.is_static()
        && field.access_flags.is_final()
        && let Some(val) = initial_value
    {
        if val.is_default() {
            initial_value = None;
        } else {
            out.push_str(
                "# The value of this static final field might be set in the static constructor\n",
            );
        }
    }

    let field_ref = module.field(field.field_idx)?;
    out.push_str(".field ");
    write_access_and_hiddenapi_flags(out, field.access_flags, field.hiddenapi, FlagTarget::Field);
    write_simple_name(out, module.string(field_ref.name_idx)?);
    out.push(':');
    write_type_descriptor_quoted(out, module.type_desc(field_ref.type_idx)?);

    if let Some(val) = initial_value {
        out.push_str(" = ");
        write_encoded_value(out, module, val, 0, implicit_class)?;
    }
    out.push('\n');

    if !field.annotations.is_empty() {
        write_annotations(out, module, &field.annotations, 4, implicit_class)?;
        out.push_str(".end field\n");
    }

    Ok(())
}

fn is_wide_type(desc: &str) -> bool {
    desc == "J" || desc == "D"
}

fn write_method(
    out: &mut String,
    module: &DexModule,
    class_type: TypeIdx,
    method: &MethodDef,
    options: &SmaliOptions,
    implicit_class: Option<TypeIdx>,
    accessor_resolver: Option<&SyntheticAccessorResolver<'_>>,
) -> DexResult<()> {
    let method_ref = module.method(method.method_idx)?;
    let proto = module.proto(method_ref.proto_idx)?;
    let is_static = method.access_flags.contains(AccessFlags::STATIC);
    let mut param_reg_count: i32 = if is_static { 0 } else { 1 };

    out.push_str(".method ");
    write_access_and_hiddenapi_flags(
        out,
        method.access_flags,
        method.hiddenapi,
        FlagTarget::Method,
    );
    write_simple_name(out, module.string(method_ref.name_idx)?);
    out.push('(');
    for &param_type_idx in &proto.parameters {
        let ptype = module.type_desc(param_type_idx)?;
        write_type_descriptor_quoted(out, ptype);
        param_reg_count += if is_wide_type(&ptype.to_string_lossy()) {
            2
        } else {
            1
        };
    }
    out.push(')');
    write_type_descriptor_quoted(out, module.type_desc(proto.return_type_idx)?);
    out.push('\n');

    if let Some(body) = &method.body {
        if options.use_locals_directive {
            let locals = i32::from(body.registers_size) - param_reg_count;
            let _ = writeln!(out, "    .locals {locals}");
        } else {
            let _ = writeln!(out, "    .registers {}", body.registers_size);
        }
    }

    write_parameters(
        out,
        module,
        method,
        &proto.parameters,
        options,
        implicit_class,
    )?;

    if !method.annotations.is_empty() {
        write_annotations(out, module, &method.annotations, 4, implicit_class)?;
    }

    if let Some(body) = &method.body {
        let mut body_out = String::new();
        write_method_body_with_resolver(
            &mut body_out,
            module,
            class_type,
            method,
            body,
            options,
            accessor_resolver,
        )?;
        if !body_out.is_empty() {
            out.push('\n');
            out.push_str(&body_out);
        }
    }

    out.push_str(".end method\n");
    Ok(())
}

fn write_parameters(
    out: &mut String,
    module: &DexModule,
    method: &MethodDef,
    parameters: &[TypeIdx],
    options: &SmaliOptions,
    implicit_class: Option<TypeIdx>,
) -> DexResult<()> {
    let mut reg: u32 = if method.access_flags.is_static() {
        0
    } else {
        1
    };

    for (idx, &param_type_idx) in parameters.iter().enumerate() {
        let ptype = module.type_desc(param_type_idx)?;
        let param_name = method.parameter_names.get(idx).copied().flatten();
        let param_anns = method
            .parameter_annotations
            .get(idx)
            .map_or(&[][..], Vec::as_slice);

        if (options.debug_info && param_name.is_some()) || !param_anns.is_empty() {
            let _ = write!(out, "    .param p{reg}");
            if options.debug_info
                && let Some(name_idx) = param_name
            {
                out.push_str(", ");
                write_quoted_string(out, module.string(name_idx)?);
            }
            out.push_str("    # ");
            write_type_descriptor_quoted(out, ptype);
            out.push('\n');

            if !param_anns.is_empty() {
                write_annotations(out, module, param_anns, 8, implicit_class)?;
                out.push_str("    .end param\n");
            }
        }

        reg = reg.saturating_add(if is_wide_type(&ptype.to_string_lossy()) {
            2
        } else {
            1
        });
    }

    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use dexutils_dex::annotations::AnnotationVisibility;
    use dexutils_dex::encoded_value::{AnnotationElement, EncodedAnnotation, EncodedValue};
    use dexutils_dex::instruction::{DecodedInstruction, Regs};
    use dexutils_dex::model::{DexProvenance, FieldRef, MethodBody, MethodRef, ProtoDef};
    use dexutils_dex::mutf8::Mutf8String;
    use dexutils_dex::reader::Endian;
    use dexutils_dex::types::{ClassIdx, FieldIdx, MethodIdx, ProtoIdx, StringIdx};
    use dexutils_dex::version::DexVersion;

    fn build_fixture() -> (DexModule, ClassDef) {
        let module = DexModule {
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
            strings: vec![
                Mutf8String::from_str_lossy("Lcom/example/Demo;"),
                Mutf8String::from_str_lossy("Ljava/lang/Object;"),
                Mutf8String::from_str_lossy("Demo.java"),
                Mutf8String::from_str_lossy("Ljava/io/Serializable;"),
                Mutf8String::from_str_lossy("Lcom/example/Ann;"),
                Mutf8String::from_str_lossy("value"),
                Mutf8String::from_str_lossy("DEF"),
                Mutf8String::from_str_lossy("NON_DEF"),
                Mutf8String::from_str_lossy("I"),
                Mutf8String::from_str_lossy("<clinit>"),
                Mutf8String::from_str_lossy("V"),
                Mutf8String::from_str_lossy("abs"),
                Mutf8String::from_str_lossy("J"),
                Mutf8String::from_str_lossy("a"),
                Mutf8String::from_str_lossy("b"),
                Mutf8String::from_str_lossy("empty"),
            ],
            types: vec![
                StringIdx(0),  // 0: Demo
                StringIdx(1),  // 1: Object
                StringIdx(3),  // 2: Serializable
                StringIdx(4),  // 3: Ann
                StringIdx(8),  // 4: I
                StringIdx(10), // 5: V
                StringIdx(12), // 6: J
            ],
            protos: vec![
                ProtoDef {
                    shorty_idx: StringIdx(10),
                    return_type_idx: TypeIdx(5),
                    parameters: vec![],
                },
                ProtoDef {
                    shorty_idx: StringIdx(10),
                    return_type_idx: TypeIdx(5),
                    parameters: vec![TypeIdx(6), TypeIdx(4)],
                },
            ],
            fields: vec![
                FieldRef {
                    class_idx: TypeIdx(0),
                    type_idx: TypeIdx(4),
                    name_idx: StringIdx(6),
                },
                FieldRef {
                    class_idx: TypeIdx(0),
                    type_idx: TypeIdx(4),
                    name_idx: StringIdx(7),
                },
            ],
            methods: vec![
                MethodRef {
                    class_idx: TypeIdx(0),
                    proto_idx: ProtoIdx(0),
                    name_idx: StringIdx(9),
                },
                MethodRef {
                    class_idx: TypeIdx(0),
                    proto_idx: ProtoIdx(1),
                    name_idx: StringIdx(11),
                },
                MethodRef {
                    class_idx: TypeIdx(0),
                    proto_idx: ProtoIdx(0),
                    name_idx: StringIdx(15),
                },
            ],
            call_sites: vec![],
            method_handles: vec![],
            classes: vec![],
            has_hiddenapi_section: false,
            warnings: vec![],
        };

        let class = ClassDef {
            class_def_idx: ClassIdx(0),
            type_idx: TypeIdx(0),
            access_flags: AccessFlags(AccessFlags::PUBLIC | AccessFlags::ABSTRACT),
            superclass_idx: Some(TypeIdx(1)),
            interfaces: vec![TypeIdx(2)],
            source_file_idx: Some(StringIdx(2)),
            annotations: vec![AnnotationItem {
                visibility: AnnotationVisibility::Runtime,
                annotation: EncodedAnnotation {
                    type_idx: TypeIdx(3),
                    elements: vec![AnnotationElement {
                        name_idx: StringIdx(5),
                        value: EncodedValue::Int(1),
                    }],
                },
            }],
            static_fields: vec![
                FieldDef {
                    field_idx: FieldIdx(0),
                    access_flags: AccessFlags(
                        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FINAL,
                    ),
                    hiddenapi: None,
                    initial_value: Some(EncodedValue::Int(0)),
                    annotations: vec![],
                },
                FieldDef {
                    field_idx: FieldIdx(1),
                    access_flags: AccessFlags(
                        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FINAL,
                    ),
                    hiddenapi: None,
                    initial_value: Some(EncodedValue::Int(42)),
                    annotations: vec![AnnotationItem {
                        visibility: AnnotationVisibility::Build,
                        annotation: EncodedAnnotation {
                            type_idx: TypeIdx(3),
                            elements: vec![],
                        },
                    }],
                },
            ],
            instance_fields: vec![],
            direct_methods: vec![MethodDef {
                method_idx: MethodIdx(0),
                access_flags: AccessFlags(AccessFlags::STATIC | AccessFlags::CONSTRUCTOR),
                hiddenapi: None,
                annotations: vec![],
                parameter_annotations: vec![],
                parameter_names: vec![],
                body: Some(MethodBody {
                    registers_size: 1,
                    ins_size: 0,
                    outs_size: 0,
                    insns_size: 5,
                    instructions: vec![
                        DecodedInstruction {
                            address: 0,
                            code_units: 2,
                            kind: InstructionKind::Op {
                                opcode: 0x67, // sput
                                regs: Regs::one(0),
                                literal: None,
                                branch_offset: None,
                                reference: Some(RefOperand::Field(FieldIdx(0))),
                                reference2: None,
                            },
                        },
                        DecodedInstruction {
                            address: 2,
                            code_units: 2,
                            kind: InstructionKind::Op {
                                opcode: 0x67, // sput
                                regs: Regs::one(0),
                                literal: None,
                                branch_offset: None,
                                reference: Some(RefOperand::Field(FieldIdx(1))),
                                reference2: None,
                            },
                        },
                        DecodedInstruction {
                            address: 4,
                            code_units: 1,
                            kind: InstructionKind::Op {
                                opcode: 0x0e,
                                regs: Regs::None,
                                literal: None,
                                branch_offset: None,
                                reference: None,
                                reference2: None,
                            },
                        },
                    ],
                    try_blocks: vec![],
                    line_start: None,
                    debug_events: vec![],
                }),
            }],
            virtual_methods: vec![
                MethodDef {
                    method_idx: MethodIdx(1),
                    access_flags: AccessFlags(AccessFlags::PUBLIC | AccessFlags::ABSTRACT),
                    hiddenapi: None,
                    annotations: vec![],
                    parameter_annotations: vec![
                        vec![],
                        vec![AnnotationItem {
                            visibility: AnnotationVisibility::Runtime,
                            annotation: EncodedAnnotation {
                                type_idx: TypeIdx(3),
                                elements: vec![],
                            },
                        }],
                    ],
                    parameter_names: vec![Some(StringIdx(13)), Some(StringIdx(14))],
                    body: None,
                },
                MethodDef {
                    method_idx: MethodIdx(2),
                    access_flags: AccessFlags(AccessFlags::PUBLIC),
                    hiddenapi: None,
                    annotations: vec![],
                    parameter_annotations: vec![],
                    parameter_names: vec![],
                    body: Some(MethodBody {
                        registers_size: 1,
                        ins_size: 1,
                        outs_size: 0,
                        insns_size: 0,
                        instructions: vec![],
                        try_blocks: vec![],
                        line_start: None,
                        debug_events: vec![],
                    }),
                },
            ],
        };

        (module, class)
    }

    #[test]
    fn writes_class_sections_clinit_rules_and_params() {
        let (module, class) = build_fixture();
        let text = write_class(&module, &class, &SmaliOptions::default()).unwrap();

        // Check section ordering.
        let pos_class = text.find(".class ").unwrap();
        let pos_super = text.find(".super ").unwrap();
        let pos_source = text.find(".source ").unwrap();
        let pos_ifaces = text.find("\n# interfaces\n").unwrap();
        let pos_anns = text.find("\n\n# annotations\n").unwrap();
        let pos_sfields = text.find("\n\n# static fields\n").unwrap();
        let pos_dmethods = text.find("\n\n# direct methods\n").unwrap();
        let pos_vmethods = text.find("\n\n# virtual methods\n").unwrap();
        assert!(pos_class < pos_super);
        assert!(pos_super < pos_source);
        assert!(pos_source < pos_ifaces);
        assert!(pos_ifaces < pos_anns);
        assert!(pos_anns < pos_sfields);
        assert!(pos_sfields < pos_dmethods);
        assert!(pos_dmethods < pos_vmethods);

        // Static final default value elided, non-default commented.
        assert!(text.contains(".field public static final DEF:I\n"));
        assert!(text.contains(
            "# The value of this static final field might be set in the static constructor\n.field public static final NON_DEF:I = 0x2a\n"
        ));
        assert!(text.contains(".end field\n"));

        // Wide parameter advances p1 -> p3 for non-static method (p0 = this).
        assert!(text.contains("    .param p1, \"a\"    # J\n"));
        assert!(text.contains("    .param p3, \"b\"    # I\n"));
        assert!(text.contains("    .end param\n"));

        // Empty method body omits spurious blank line before `.end method`.
        assert!(text.contains("    .registers 1\n.end method\n"));
    }
}
