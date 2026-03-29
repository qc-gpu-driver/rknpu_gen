mod clang_ast;
mod pragma;

pub use clang_ast::{BoundAstRegion, bind_pragma, bind_pragmas, dump_ast_json};
pub use pragma::scan_pragmas;
