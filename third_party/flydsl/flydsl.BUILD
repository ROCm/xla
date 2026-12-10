# This package imports the C++ part of FlyDSL (https://github.com/ROCm/FlyDSL).
#
# The targets mirror FlyDSL's CMake libraries:
#   FlyCore              lib/Core                        (CMake: FlyCore)
#   FlyDialect           lib/Dialect/Fly                 (CMake: MLIRFlyDialect)
#   FlyKtraceDialect     lib/Dialect/FlyKtrace           (CMake: MLIRFlyKtraceDialect)
#   FlyROCDLDialect      lib/Dialect/FlyROCDL            (CMake: MLIRFlyROCDLDialect)
#   FlyToROCDL           lib/Conversion/FlyToROCDL       (CMake: MLIRFlyToROCDL)
#   FlyKtraceToROCDL     lib/Conversion/FlyKtraceToROCDL (CMake: MLIRFlyKtraceToROCDL)
#   fly-opt              tools/fly-opt
# Not built: the Python bindings, the Python front end, the HIP runtime wrappers
# and the kernels.

load("@llvm-project//mlir:tblgen.bzl", "gentbl_cc_library", "td_library")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_visibility = ["//visibility:public"],
    features = [
        "-layering_check",
        "-parse_headers",
        "-use_header_modules",
    ],
)

licenses(["notice"])

exports_files(["LICENSE"])

# FlyDSL's CMake sets these: the list of backends (only ROCDL exists) and
# whether LLD is linked in, so that emitting a GPU binary never has to find an
# `ld.lld` executable at run time.
_FLYDSL_DEFINES = [
    "FLYDSL_BACKEND_COUNT=1",
    "FLYDSL_BACKEND_0=rocdl",
    "FLYDSL_HAS_LLD_LIBRARY",
]

td_library(
    name = "td_files",
    srcs = glob(["include/flydsl/**/*.td"]),
    includes = ["include"],
    deps = [
        "@llvm-project//mlir:AttrTdFiles",
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:BytecodeOpInterfaceTdFiles",
        "@llvm-project//mlir:GPUOpsTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:LLVMOpsTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:PassBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

# ---- Fly dialect -------------------------------------------------------------

gentbl_cc_library(
    name = "fly_dialect_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/Fly/IR/FlyDialect.h.inc": ["-gen-dialect-decls"],
        "include/flydsl/Dialect/Fly/IR/FlyDialect.cpp.inc": ["-gen-dialect-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/Fly/IR/FlyDialect.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_interfaces_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/Fly/IR/FlyAttrInterfaces.h.inc": ["-gen-attr-interface-decls"],
        "include/flydsl/Dialect/Fly/IR/FlyAttrInterfaces.cpp.inc": ["-gen-attr-interface-defs"],
        "include/flydsl/Dialect/Fly/IR/FlyTypeInterfaces.h.inc": ["-gen-type-interface-decls"],
        "include/flydsl/Dialect/Fly/IR/FlyTypeInterfaces.cpp.inc": ["-gen-type-interface-defs"],
        "include/flydsl/Dialect/Fly/IR/FlyOpInterfaces.h.inc": ["-gen-op-interface-decls"],
        "include/flydsl/Dialect/Fly/IR/FlyOpInterfaces.cpp.inc": ["-gen-op-interface-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/Fly/IR/FlyInterfaces.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_typedefs_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/Fly/IR/FlyTypeDefs.h.inc": [
            "-gen-typedef-decls",
            "-typedefs-dialect=fly",
        ],
        "include/flydsl/Dialect/Fly/IR/FlyTypeDefs.cpp.inc": [
            "-gen-typedef-defs",
            "-typedefs-dialect=fly",
        ],
        "include/flydsl/Dialect/Fly/IR/FlyTypeConstraints.h.inc": [
            "-gen-type-constraint-decls",
            "-typedefs-dialect=fly",
        ],
        "include/flydsl/Dialect/Fly/IR/FlyTypeConstraints.cpp.inc": [
            "-gen-type-constraint-defs",
            "-typedefs-dialect=fly",
        ],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/Fly/IR/FlyTypeDefs.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_attrdefs_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/Fly/IR/FlyEnums.h.inc": ["-gen-enum-decls"],
        "include/flydsl/Dialect/Fly/IR/FlyEnums.cpp.inc": ["-gen-enum-defs"],
        "include/flydsl/Dialect/Fly/IR/FlyAttrDefs.h.inc": [
            "-gen-attrdef-decls",
            "-attrdefs-dialect=fly",
        ],
        "include/flydsl/Dialect/Fly/IR/FlyAttrDefs.cpp.inc": [
            "-gen-attrdef-defs",
            "-attrdefs-dialect=fly",
        ],
        "include/flydsl/Dialect/Fly/IR/FlyAttrConstraints.h.inc": [
            "-gen-attr-constraint-decls",
            "-attrdefs-dialect=fly",
        ],
        "include/flydsl/Dialect/Fly/IR/FlyAttrConstraints.cpp.inc": [
            "-gen-attr-constraint-defs",
            "-attrdefs-dialect=fly",
        ],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/Fly/IR/FlyAttrDefs.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_ops_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/Fly/IR/FlyOps.h.inc": ["-gen-op-decls"],
        "include/flydsl/Dialect/Fly/IR/FlyOps.cpp.inc": ["-gen-op-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/Fly/IR/FlyOps.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_transforms_inc_gen",
    tbl_outs = {"include/flydsl/Dialect/Fly/Transforms/Passes.h.inc": [
        "-gen-pass-decls",
        "-name=Fly",
    ]},
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/Fly/Transforms/Passes.td",
    deps = [":td_files"],
)

# ---- FlyKtrace dialect -------------------------------------------------------

gentbl_cc_library(
    name = "fly_ktrace_dialect_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/FlyKtrace/IR/Dialect.h.inc": ["-gen-dialect-decls"],
        "include/flydsl/Dialect/FlyKtrace/IR/Dialect.cpp.inc": ["-gen-dialect-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/FlyKtrace/IR/Dialect.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_ktrace_typedefs_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/FlyKtrace/IR/TypeDefs.h.inc": [
            "-gen-typedef-decls",
            "-typedefs-dialect=fly_ktrace",
        ],
        "include/flydsl/Dialect/FlyKtrace/IR/TypeDefs.cpp.inc": [
            "-gen-typedef-defs",
            "-typedefs-dialect=fly_ktrace",
        ],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/FlyKtrace/IR/TypeDefs.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_ktrace_ops_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/FlyKtrace/IR/Ops.h.inc": ["-gen-op-decls"],
        "include/flydsl/Dialect/FlyKtrace/IR/Ops.cpp.inc": ["-gen-op-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/FlyKtrace/IR/Ops.td",
    deps = [":td_files"],
)

# ---- FlyROCDL dialect --------------------------------------------------------

gentbl_cc_library(
    name = "fly_rocdl_dialect_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/FlyROCDL/IR/Dialect.h.inc": ["-gen-dialect-decls"],
        "include/flydsl/Dialect/FlyROCDL/IR/Dialect.cpp.inc": ["-gen-dialect-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/FlyROCDL/IR/Dialect.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_rocdl_atom_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/FlyROCDL/IR/Atom.h.inc": [
            "-gen-typedef-decls",
            "-typedefs-dialect=fly_rocdl",
        ],
        "include/flydsl/Dialect/FlyROCDL/IR/Atom.cpp.inc": [
            "-gen-typedef-defs",
            "-typedefs-dialect=fly_rocdl",
        ],
        "include/flydsl/Dialect/FlyROCDL/IR/AtomStateEnums.h.inc": [
            "-gen-enum-decls",
            "-typedefs-dialect=fly_rocdl",
        ],
        "include/flydsl/Dialect/FlyROCDL/IR/AtomStateEnums.cpp.inc": [
            "-gen-enum-defs",
            "-typedefs-dialect=fly_rocdl",
        ],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/FlyROCDL/IR/Atom.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_rocdl_attrdefs_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/FlyROCDL/IR/AttrDefs.h.inc": [
            "-gen-attrdef-decls",
            "-attrdefs-dialect=fly_rocdl",
        ],
        "include/flydsl/Dialect/FlyROCDL/IR/AttrDefs.cpp.inc": [
            "-gen-attrdef-defs",
            "-attrdefs-dialect=fly_rocdl",
        ],
        "include/flydsl/Dialect/FlyROCDL/IR/AttrEnums.h.inc": [
            "-gen-enum-decls",
            "-attrdefs-dialect=fly_rocdl",
        ],
        "include/flydsl/Dialect/FlyROCDL/IR/AttrEnums.cpp.inc": [
            "-gen-enum-defs",
            "-attrdefs-dialect=fly_rocdl",
        ],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/FlyROCDL/IR/AttrDefs.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_rocdl_ops_inc_gen",
    tbl_outs = {
        "include/flydsl/Dialect/FlyROCDL/IR/Ops.h.inc": ["-gen-op-decls"],
        "include/flydsl/Dialect/FlyROCDL/IR/Ops.cpp.inc": ["-gen-op-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/FlyROCDL/IR/Ops.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_rocdl_transforms_inc_gen",
    tbl_outs = {"include/flydsl/Dialect/FlyROCDL/Transforms/Passes.h.inc": [
        "-gen-pass-decls",
        "-name=FlyROCDL",
    ]},
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Dialect/FlyROCDL/Transforms/Passes.td",
    deps = [":td_files"],
)

# ---- Conversions -------------------------------------------------------------

gentbl_cc_library(
    name = "fly_to_rocdl_inc_gen",
    tbl_outs = {"include/flydsl/Conversion/FlyToROCDL/Passes.h.inc": [
        "-gen-pass-decls",
        "-name=FlyToROCDL",
    ]},
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Conversion/FlyToROCDL/Passes.td",
    deps = [":td_files"],
)

gentbl_cc_library(
    name = "fly_ktrace_to_rocdl_inc_gen",
    tbl_outs = {"include/flydsl/Conversion/FlyKtraceToROCDL/Passes.h.inc": [
        "-gen-pass-decls",
        "-name=FlyKtraceToROCDL",
    ]},
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "include/flydsl/Conversion/FlyKtraceToROCDL/Passes.td",
    deps = [":td_files"],
)

# ---- Headers -----------------------------------------------------------------

# Every public header and every generated one. The dialect, pass and conversion
# headers include each other across library boundaries (for example
# FlyToROCDL's Passes.td declares a pass that the FlyROCDL dialect library
# defines), so they are one unit here.
cc_library(
    name = "headers",
    hdrs = glob([
        "include/flydsl/**/*.h",
        "include/flydsl/**/*.hpp",
    ]),
    defines = _FLYDSL_DEFINES,
    includes = ["include"],
    textual_hdrs = glob([
        "include/flydsl/**/*.inc",
        "include/flydsl/**/*.def",
    ]),
    deps = [
        ":fly_attrdefs_inc_gen",
        ":fly_dialect_inc_gen",
        ":fly_interfaces_inc_gen",
        ":fly_ktrace_dialect_inc_gen",
        ":fly_ktrace_ops_inc_gen",
        ":fly_ktrace_to_rocdl_inc_gen",
        ":fly_ktrace_typedefs_inc_gen",
        ":fly_ops_inc_gen",
        ":fly_rocdl_atom_inc_gen",
        ":fly_rocdl_attrdefs_inc_gen",
        ":fly_rocdl_dialect_inc_gen",
        ":fly_rocdl_ops_inc_gen",
        ":fly_rocdl_transforms_inc_gen",
        ":fly_to_rocdl_inc_gen",
        ":fly_transforms_inc_gen",
        ":fly_typedefs_inc_gen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:BytecodeOpInterface",
        "@llvm-project//mlir:FunctionInterfaces",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InferIntRangeInterface",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:ROCDLDialect",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
    ],
)

# ---- Libraries ---------------------------------------------------------------

cc_library(
    name = "FlyCore",
    srcs = [
        "lib/Core/EmitOp.cpp",
        "lib/Core/Trait.cpp",
    ],
    deps = [
        ":headers",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:SCFDialect",
    ],
)

cc_library(
    name = "FlyDialect",
    srcs = glob([
        "lib/Dialect/Fly/IR/*.cpp",
        "lib/Dialect/Fly/Transforms/*.cpp",
        "lib/Dialect/Fly/Utils/*.cpp",
    ]),
    deps = [
        ":FlyCore",
        ":headers",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:Analysis",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ArithUtils",
        "@llvm-project//mlir:DialectUtils",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncTransforms",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:GPUToLLVMIRTranslation",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:SCFTransforms",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:ToLLVMIRTranslation",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:Transforms",
        "@llvm-project//mlir:VectorDialect",
    ],
    alwayslink = True,
)

cc_library(
    name = "FlyKtraceDialect",
    srcs = ["lib/Dialect/FlyKtrace/Dialect.cpp"],
    deps = [
        ":headers",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
    alwayslink = True,
)

cc_library(
    name = "FlyROCDLDialect",
    srcs = glob([
        "lib/Dialect/FlyROCDL/**/*.cpp",
        "lib/Dialect/FlyROCDL/**/*.h",
    ]),
    deps = [
        ":FlyDialect",
        ":headers",
        "@llvm-project//llvm:MC",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TargetParser",
        "@llvm-project//mlir:AMDGPUUtils",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ArithUtils",
        "@llvm-project//mlir:DialectUtils",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:ROCDLDialect",
        "@llvm-project//mlir:ROCDLTarget",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:VectorDialect",
    ],
    alwayslink = True,
)

cc_library(
    name = "FlyToROCDL",
    srcs = glob(["lib/Conversion/FlyToROCDL/*.cpp"]),
    deps = [
        ":FlyDialect",
        ":FlyROCDLDialect",
        ":headers",
        "@llvm-project//lld:Common",
        "@llvm-project//lld:ELF",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AMDGPUUtils",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ControlFlowTransforms",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncTransforms",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:GPUTransforms",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMCommonConversion",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:MathToROCDL",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:ROCDLDialect",
        "@llvm-project//mlir:ROCDLTarget",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:SCFTransforms",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:Transforms",
        "@llvm-project//mlir:UBDialect",
        "@llvm-project//mlir:VectorDialect",
    ],
    alwayslink = True,
)

cc_library(
    name = "FlyKtraceToROCDL",
    srcs = ["lib/Conversion/FlyKtraceToROCDL/FlyKtraceToROCDL.cpp"],
    deps = [
        ":FlyDialect",
        ":FlyKtraceDialect",
        ":headers",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:ROCDLDialect",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:UBDialect",
    ],
    alwayslink = True,
)

# Everything a compiler that generates Fly IR needs: build it, lower it, and
# emit an AMD GPU binary.
cc_library(
    name = "flydsl",
    deps = [
        ":FlyCore",
        ":FlyDialect",
        ":FlyKtraceDialect",
        ":FlyKtraceToROCDL",
        ":FlyROCDLDialect",
        ":FlyToROCDL",
        ":headers",
    ],
)

# ---- fly-opt -----------------------------------------------------------------

# The two registration entry points that fly-opt calls. They are part of
# FlyDSL's C API, which is otherwise not built.
cc_library(
    name = "FlyROCDLRegistration",
    srcs = ["lib/CAPI/Dialect/FlyROCDL/FlyROCDLDialect.cpp"],
    hdrs = ["include/flydsl-c/FlyROCDLDialect.h"],
    includes = ["include"],
    deps = [
        ":flydsl",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:CAPIIR",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:ROCDLTarget",
    ],
)

cc_binary(
    name = "fly-opt",
    srcs = ["tools/fly-opt/fly-opt.cpp"],
    deps = [
        ":FlyROCDLRegistration",
        ":flydsl",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AllExtensions",
        "@llvm-project//mlir:AllPassesAndDialects",
        "@llvm-project//mlir:AllToLLVMIRTranslations",
        "@llvm-project//mlir:CAPIIR",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MlirOptLib",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:RegisterAllDialects",
        "@llvm-project//mlir:RegisterAllExtensions",
        "@llvm-project//mlir:RegisterAllPasses",
        "@llvm-project//mlir:Support",
    ],
)
