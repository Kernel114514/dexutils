//! Class descriptor to filesystem path mapping with length shortening and collision handling.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

/// Maximum UTF-8 byte length of a single filename or directory component.
pub const MAX_FILENAME_LENGTH: usize = 255;

/// Bytes reserved for collision suffixes (`.` plus up to 5 decimal digits).
pub const NUMERIC_SUFFIX_RESERVE: usize = 6;

/// Effective maximum UTF-8 byte length of a normalized component before suffixing (`249`).
pub const EFFECTIVE_MAX_FILENAME_LENGTH: usize = MAX_FILENAME_LENGTH - NUMERIC_SUFFIX_RESERVE;

const MAX_COLLISION_SUFFIX: u32 = 99_999;
const SMALI_EXTENSION: &str = ".smali";

/// Maps Dalvik class descriptors (`Lpkg/Cls;`) to collision-free relative `.smali` paths.
#[derive(Debug)]
pub struct ClassPathMapper {
    case_insensitive: bool,
    modify_windows_reserved: bool,
    root: DirNode,
}

#[derive(Debug, Default)]
struct DirNode {
    children: HashMap<String, Vec<NodeEntry>>,
    physical_names: HashSet<String>,
    last_suffix: HashMap<String, u32>,
}

#[derive(Debug)]
enum NodeEntry {
    Dir {
        logical_name: String,
        physical_name: String,
        node: DirNode,
    },
    File {
        _physical_name: String,
    },
}

impl ClassPathMapper {
    /// Creates a new mapper with explicit case-sensitivity and Windows reserved-name settings.
    pub fn new(case_insensitive: bool, modify_windows_reserved: bool) -> Self {
        Self {
            case_insensitive,
            modify_windows_reserved,
            root: DirNode::default(),
        }
    }

    /// Maps a Dalvik class descriptor (e.g. `Ljava/lang/Object;`) to a unique relative
    /// path ending in `.smali`.
    ///
    /// Validates that the descriptor starts with `'L'`, ends with `';'`, and contains no
    /// leading, consecutive, or trailing `'/'` separators.
    pub fn path_for_class(&mut self, descriptor: &str) -> Result<PathBuf, String> {
        let segments = parse_class_descriptor(descriptor)?;
        let (class_segment, dir_segments) = segments
            .split_last()
            .ok_or_else(|| format!("not a valid dalvik class name: {descriptor}"))?;

        let mut path = PathBuf::new();
        let mut current = &mut self.root;

        for &seg in dir_segments {
            let (phys, next) = current.get_or_insert_dir(
                seg,
                self.case_insensitive,
                self.modify_windows_reserved,
            )?;
            path.push(phys);
            current = next;
        }

        let file_logical = format!("{class_segment}{SMALI_EXTENSION}");
        let file_phys = current.insert_file(
            &file_logical,
            self.case_insensitive,
            self.modify_windows_reserved,
        )?;
        path.push(file_phys);

        Ok(path)
    }
}

impl DirNode {
    fn get_or_insert_dir(
        &mut self,
        logical_name: &str,
        case_insensitive: bool,
        modify_windows_reserved: bool,
    ) -> Result<(String, &mut DirNode), String> {
        let norm_key = normalize_name(
            logical_name,
            false,
            case_insensitive,
            modify_windows_reserved,
        );

        let existing_idx = self.children.get(&norm_key).and_then(|entries| {
            entries.iter().position(|entry| match entry {
                NodeEntry::Dir {
                    logical_name: existing,
                    ..
                } => existing == logical_name,
                NodeEntry::File { .. } => false,
            })
        });

        if let Some(idx) = existing_idx {
            let entries_mut = self
                .children
                .get_mut(&norm_key)
                .ok_or_else(|| "missing directory entry".to_string())?;
            match entries_mut.get_mut(idx) {
                Some(NodeEntry::Dir {
                    physical_name,
                    node,
                    ..
                }) => Ok((physical_name.clone(), node)),
                _ => Err("directory entry index mismatch".to_string()),
            }
        } else {
            let norm_phys = normalize_name(
                logical_name,
                true,
                case_insensitive,
                modify_windows_reserved,
            );
            let (suffix, physical_name) =
                self.allocate_unique_name(&norm_key, &norm_phys, false, case_insensitive)?;

            self.last_suffix.insert(norm_key.clone(), suffix);
            let phys_key = physical_collision_key(&physical_name, case_insensitive);
            self.physical_names.insert(phys_key);

            let entries = self.children.entry(norm_key).or_default();
            entries.push(NodeEntry::Dir {
                logical_name: logical_name.to_string(),
                physical_name: physical_name.clone(),
                node: DirNode::default(),
            });

            match entries.last_mut() {
                Some(NodeEntry::Dir { node, .. }) => Ok((physical_name, node)),
                _ => Err("failed to retrieve newly inserted directory entry".to_string()),
            }
        }
    }

    fn insert_file(
        &mut self,
        logical_name: &str,
        case_insensitive: bool,
        modify_windows_reserved: bool,
    ) -> Result<String, String> {
        let norm_key = normalize_name(
            logical_name,
            false,
            case_insensitive,
            modify_windows_reserved,
        );
        let norm_phys = normalize_name(
            logical_name,
            true,
            case_insensitive,
            modify_windows_reserved,
        );
        let (suffix, physical_name) =
            self.allocate_unique_name(&norm_key, &norm_phys, true, case_insensitive)?;

        self.last_suffix.insert(norm_key.clone(), suffix);
        let phys_key = physical_collision_key(&physical_name, case_insensitive);
        self.physical_names.insert(phys_key);

        self.children
            .entry(norm_key)
            .or_default()
            .push(NodeEntry::File {
                _physical_name: physical_name.clone(),
            });

        Ok(physical_name)
    }

    fn allocate_unique_name(
        &self,
        norm_key: &str,
        norm_phys: &str,
        is_file: bool,
        case_insensitive: bool,
    ) -> Result<(u32, String), String> {
        let start = self
            .last_suffix
            .get(norm_key)
            .map_or(0, |&s| s.saturating_add(1));
        for suffix in start..=MAX_COLLISION_SUFFIX {
            let candidate = if suffix == 0 {
                norm_phys.to_string()
            } else if is_file {
                add_suffix_before_extension(norm_phys, &format!(".{suffix}"))
            } else {
                format!("{norm_phys}.{suffix}")
            };

            let phys_key = physical_collision_key(&candidate, case_insensitive);
            if !self.physical_names.contains(&phys_key) {
                return Ok((suffix, candidate));
            }
        }
        Err(format!(
            "exceeded maximum collision suffix ({MAX_COLLISION_SUFFIX}) for '{norm_phys}'"
        ))
    }
}

fn physical_collision_key(name: &str, case_insensitive: bool) -> String {
    if case_insensitive {
        name.to_lowercase()
    } else {
        name.to_string()
    }
}

fn parse_class_descriptor(descriptor: &str) -> Result<Vec<&str>, String> {
    if !descriptor.starts_with('L') || !descriptor.ends_with(';') || descriptor.len() < 3 {
        return Err(format!("not a valid dalvik class name: {descriptor}"));
    }
    let inner = &descriptor[1..descriptor.len() - 1];
    let segments: Vec<&str> = inner.split('/').collect();
    if segments.iter().any(|s| s.is_empty()) {
        return Err(format!("not a valid dalvik class name: {descriptor}"));
    }
    Ok(segments)
}

fn normalize_name(
    logical_name: &str,
    preserve_case: bool,
    case_insensitive: bool,
    modify_windows_reserved: bool,
) -> String {
    let mut name = if !preserve_case && case_insensitive {
        logical_name.to_lowercase()
    } else {
        logical_name.to_string()
    };

    if modify_windows_reserved && is_windows_reserved(&name) {
        name = add_suffix_before_extension(&name, "#");
    }

    if name.len() > EFFECTIVE_MAX_FILENAME_LENGTH {
        name = shorten_path_component(&name, name.len() - EFFECTIVE_MAX_FILENAME_LENGTH);
    }

    name
}

fn is_windows_reserved(name: &str) -> bool {
    let base = name.split('.').next().unwrap_or(name);
    let upper = base.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

fn add_suffix_before_extension(path_element: &str, suffix: &str) -> String {
    match path_element.rfind('.') {
        Some(dot) => {
            let mut out = String::with_capacity(path_element.len() + suffix.len());
            out.push_str(&path_element[..dot]);
            out.push_str(suffix);
            out.push_str(&path_element[dot..]);
            out
        }
        None => format!("{path_element}{suffix}"),
    }
}

fn shorten_path_component(component: &str, bytes_to_remove: usize) -> String {
    // Account for the single-byte `'#'` placeholder replacing the removed middle run.
    let target_remove = bytes_to_remove + 1;
    let chars: Vec<char> = component.chars().collect();
    if chars.is_empty() {
        return "#".to_string();
    }

    let mid = chars.len() / 2;
    let mut first_end = mid; // exclusive
    let mut second_start = mid + 1; // inclusive
    let mut removed = chars[mid].len_utf8();

    if chars.len().is_multiple_of(2) && removed < target_remove && second_start < chars.len() {
        removed += chars[second_start].len_utf8();
        second_start += 1;
    }

    while removed < target_remove && (first_end > 0 || second_start < chars.len()) {
        if first_end > 0 {
            first_end -= 1;
            removed += chars[first_end].len_utf8();
        }
        if removed < target_remove && second_start < chars.len() {
            removed += chars[second_start].len_utf8();
            second_start += 1;
        }
    }

    let mut out = String::with_capacity(component.len().saturating_sub(removed) + 1);
    for &c in &chars[..first_end] {
        out.push(c);
    }
    out.push('#');
    for &c in &chars[second_start..] {
        out.push(c);
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_smali_v3() {
        assert_eq!(MAX_FILENAME_LENGTH, 255);
        assert_eq!(NUMERIC_SUFFIX_RESERVE, 6);
        assert_eq!(EFFECTIVE_MAX_FILENAME_LENGTH, 249);
    }

    #[test]
    fn basic_and_root_package_paths() {
        let mut mapper = ClassPathMapper::new(false, false);
        assert_eq!(
            mapper.path_for_class("Ljava/lang/Object;").unwrap(),
            PathBuf::from("java/lang/Object.smali")
        );
        assert_eq!(
            mapper.path_for_class("Ljava/lang/String;").unwrap(),
            PathBuf::from("java/lang/String.smali")
        );
        assert_eq!(
            mapper.path_for_class("LTopLevel;").unwrap(),
            PathBuf::from("TopLevel.smali")
        );
    }

    #[test]
    fn invalid_descriptors_rejected() {
        let mut mapper = ClassPathMapper::new(false, false);
        for bad in [
            "",
            "L;",
            "java/lang/Object;",
            "Ljava/lang/Object",
            "L/a/B;",
            "La//B;",
            "La/B/;",
            "I",
        ] {
            assert!(
                mapper.path_for_class(bad).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    #[test]
    fn windows_reserved_names() {
        let mut mapper = ClassPathMapper::new(true, true);
        assert_eq!(
            mapper.path_for_class("LCON;").unwrap(),
            PathBuf::from("CON#.smali")
        );
        assert_eq!(
            mapper.path_for_class("Lcon;").unwrap(),
            PathBuf::from("con#.1.smali")
        );
        assert_eq!(
            mapper.path_for_class("LCOM1/aux;").unwrap(),
            PathBuf::from("COM1#/aux#.smali")
        );
        assert_eq!(
            mapper.path_for_class("Llpt9/Prn;").unwrap(),
            PathBuf::from("lpt9#/Prn#.smali")
        );
        // Non-reserved names unchanged
        assert_eq!(
            mapper.path_for_class("LCOM0/CONSOLE;").unwrap(),
            PathBuf::from("COM0/CONSOLE.smali")
        );
        assert_eq!(
            mapper.path_for_class("LCON.foo;").unwrap(),
            PathBuf::from("CON.foo#.smali")
        );
    }

    #[test]
    fn case_insensitive_file_and_directory_collisions() {
        let mut mapper = ClassPathMapper::new(true, false);
        assert_eq!(
            mapper.path_for_class("LPkg/Foo;").unwrap(),
            PathBuf::from("Pkg/Foo.smali")
        );
        assert_eq!(
            mapper.path_for_class("LPkg/foo;").unwrap(),
            PathBuf::from("Pkg/foo.1.smali")
        );
        assert_eq!(
            mapper.path_for_class("LPkg/FOO;").unwrap(),
            PathBuf::from("Pkg/FOO.2.smali")
        );
        assert_eq!(
            mapper.path_for_class("Lpkg/Bar;").unwrap(),
            PathBuf::from("pkg.1/Bar.smali")
        );
        // Exact logical match reuses existing directory
        assert_eq!(
            mapper.path_for_class("Lpkg/Baz;").unwrap(),
            PathBuf::from("pkg.1/Baz.smali")
        );
    }

    #[test]
    fn case_sensitive_keeps_distinct_names() {
        let mut mapper = ClassPathMapper::new(false, false);
        assert_eq!(
            mapper.path_for_class("LPkg/Foo;").unwrap(),
            PathBuf::from("Pkg/Foo.smali")
        );
        assert_eq!(
            mapper.path_for_class("LPkg/foo;").unwrap(),
            PathBuf::from("Pkg/foo.smali")
        );
        assert_eq!(
            mapper.path_for_class("Lpkg/Foo;").unwrap(),
            PathBuf::from("pkg/Foo.smali")
        );
    }

    #[test]
    fn long_ascii_and_multibyte_components_shortened() {
        let mut mapper = ClassPathMapper::new(false, false);
        let long_ascii = format!("L{};", "a".repeat(300));
        let p = mapper.path_for_class(&long_ascii).unwrap();
        let name = p.file_name().unwrap().to_str().unwrap();
        assert!(name.len() <= EFFECTIVE_MAX_FILENAME_LENGTH);
        assert!(name.contains('#'));
        assert!(name.ends_with(".smali"));

        // 100 3-byte UTF-8 chars = 300 bytes
        let long_cjk = format!("L{};", "中".repeat(100));
        let p2 = mapper.path_for_class(&long_cjk).unwrap();
        let name2 = p2.file_name().unwrap().to_str().unwrap();
        assert!(name2.len() <= EFFECTIVE_MAX_FILENAME_LENGTH);
        assert!(name2.contains('#'));
        assert!(name2.ends_with(".smali"));
    }

    #[test]
    fn file_directory_collision_avoids_duplicate_physical_name() {
        let mut mapper = ClassPathMapper::new(false, false);
        // `Foo.smali` file vs `Foo.smali` directory
        assert_eq!(
            mapper.path_for_class("LFoo;").unwrap(),
            PathBuf::from("Foo.smali")
        );
        assert_eq!(
            mapper.path_for_class("LFoo.smali/Bar;").unwrap(),
            PathBuf::from("Foo.smali.1/Bar.smali")
        );
    }
}
