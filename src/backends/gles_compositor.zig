//! Cross-platform OpenGL ES 3.0 + EGL zero-copy `VideoPresentCompositor` and
//! `GlProcs` / `EglProcs` dynamic loader (Linux DMABUF, Android `AHardwareBuffer`,
//! Windows ANGLE-D3D11 `OpenSharedResource1` + `IDXGIKeyedMutex`, macOS ANGLE-Metal).
//!
//! Zero compile-time `<GLES3/gl3.h>`, `<EGL/egl.h>`, or `<d3d11_1.h>` headers are
//! required, keeping cross-compilation from any host completely self-contained.

const std = @import("std");
const builtin = @import("builtin");
const geom = @import("../core/geom.zig");
const ext = @import("../core/external_texture.zig");
const compositor = @import("../core/compositor.zig");
const scheduler = @import("../core/scheduler.zig");
const color_conv = @import("../core/color.zig");
const ProcAddressFn = scheduler.ProcAddressFn;

pub const GlProcs = struct {
    pub const GL_FALSE: u8 = 0;
    pub const GL_TRUE: u8 = 1;
    pub const GL_ZERO: u32 = 0;
    pub const GL_ONE: u32 = 1;
    pub const GL_TRIANGLES: u32 = 0x0004;
    pub const GL_ONE_MINUS_SRC_COLOR: u32 = 0x0301;
    pub const GL_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
    pub const GL_DST_ALPHA: u32 = 0x0304;
    pub const GL_ONE_MINUS_DST_ALPHA: u32 = 0x0305;
    pub const GL_DST_COLOR: u32 = 0x0306;
    pub const GL_FUNC_ADD: u32 = 0x8006;
    pub const GL_BLEND: u32 = 0x0BE2;
    pub const GL_SCISSOR_BOX: u32 = 0x0C10;
    pub const GL_SCISSOR_TEST: u32 = 0x0C11;
    pub const GL_DEPTH_TEST: u32 = 0x0B71;
    pub const GL_STENCIL_TEST: u32 = 0x0B90;
    pub const GL_CULL_FACE: u32 = 0x0B44;
    pub const GL_VIEWPORT: u32 = 0x0BA2;
    pub const GL_BLEND_SRC_RGB: u32 = 0x80C9;
    pub const GL_BLEND_DST_RGB: u32 = 0x80CA;
    pub const GL_BLEND_SRC_ALPHA: u32 = 0x80CB;
    pub const GL_BLEND_DST_ALPHA: u32 = 0x80CC;
    pub const GL_UNPACK_ALIGNMENT: u32 = 0x0CF5;
    pub const GL_PACK_ALIGNMENT: u32 = 0x0D05;
    pub const GL_UNPACK_ROW_LENGTH: u32 = 0x0CF2;
    pub const GL_TEXTURE_2D: u32 = 0x0DE1;
    pub const GL_TEXTURE_EXTERNAL_OES: u32 = 0x8D65;
    pub const GL_TEXTURE_BINDING_2D: u32 = 0x8069;
    pub const GL_TEXTURE0: u32 = 0x84C0;
    pub const GL_TEXTURE1: u32 = 0x84C1;
    pub const GL_TEXTURE2: u32 = 0x84C2;
    pub const GL_ACTIVE_TEXTURE: u32 = 0x84E0;
    pub const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;
    pub const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
    pub const GL_TEXTURE_WRAP_S: u32 = 0x2802;
    pub const GL_TEXTURE_WRAP_T: u32 = 0x2803;
    pub const GL_NEAREST: i32 = 0x2600;
    pub const GL_LINEAR: i32 = 0x2601;
    pub const GL_CLAMP_TO_EDGE: i32 = 0x812F;
    pub const GL_RED: u32 = 0x1903;
    pub const GL_RG: u32 = 0x8227;
    pub const GL_R8: u32 = 0x8229;
    pub const GL_RG8: u32 = 0x822B;
    pub const GL_RGBA: u32 = 0x1908;
    pub const GL_BGRA_EXT: u32 = 0x80E1;
    pub const GL_RGBA8: u32 = 0x8058;
    pub const GL_RGB10_A2: u32 = 0x8059;
    pub const GL_R16F: u32 = 0x822D;
    pub const GL_RG16F: u32 = 0x822F;
    pub const GL_RGBA16F: u32 = 0x881A;
    pub const GL_RGBA32UI: u32 = 0x8D70;
    pub const GL_RGBA_INTEGER: u32 = 0x8D99;
    pub const GL_UNSIGNED_BYTE: u32 = 0x1401;
    pub const GL_UNSIGNED_SHORT: u32 = 0x1403;
    pub const GL_UNSIGNED_INT: u32 = 0x1405;
    pub const GL_FLOAT: u32 = 0x1406;
    pub const GL_HALF_FLOAT: u32 = 0x140B;
    pub const GL_UNSIGNED_INT_2_10_10_10_REV: u32 = 0x8368;
    pub const GL_COLOR_BUFFER_BIT: u32 = 0x00004000;
    pub const GL_VERSION: u32 = 0x1F02;
    pub const GL_EXTENSIONS: u32 = 0x1F03;
    pub const GL_NUM_EXTENSIONS: u32 = 0x821D;
    pub const GL_FRAGMENT_SHADER: u32 = 0x8B30;
    pub const GL_VERTEX_SHADER: u32 = 0x8B31;
    pub const GL_COMPILE_STATUS: u32 = 0x8B81;
    pub const GL_LINK_STATUS: u32 = 0x8B82;
    pub const GL_CURRENT_PROGRAM: u32 = 0x8B8D;
    pub const GL_VERTEX_ARRAY_BINDING: u32 = 0x85B5;
    pub const GL_ARRAY_BUFFER: u32 = 0x8892;
    pub const GL_ARRAY_BUFFER_BINDING: u32 = 0x8894;
    pub const GL_STREAM_DRAW: u32 = 0x88E0;
    pub const GL_FRAMEBUFFER: u32 = 0x8D40;
    pub const GL_READ_FRAMEBUFFER: u32 = 0x8CA8;
    pub const GL_DRAW_FRAMEBUFFER: u32 = 0x8CA9;
    pub const GL_FRAMEBUFFER_BINDING: u32 = 0x8CA6;
    pub const GL_DRAW_FRAMEBUFFER_BINDING: u32 = 0x8CA6;
    pub const GL_READ_FRAMEBUFFER_BINDING: u32 = 0x8CAA;
    pub const GL_RENDERBUFFER: u32 = 0x8D41;
    pub const GL_MAX_SAMPLES: u32 = 0x8D57;
    pub const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
    pub const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;
    pub const GL_STENCIL_ATTACHMENT: u32 = 0x8D20;
    pub const GL_DEPTH_STENCIL_ATTACHMENT: u32 = 0x821A;
    pub const GL_STENCIL_INDEX8: u32 = 0x8D48;
    pub const GL_DEPTH24_STENCIL8: u32 = 0x88F0;
    pub const GL_COLOR_WRITEMASK: u32 = 0x0C23;
    pub const GL_PIXEL_UNPACK_BUFFER: u32 = 0x88EC;
    pub const GL_PIXEL_UNPACK_BUFFER_BINDING: u32 = 0x88EF;
    pub const GL_SAMPLER_BINDING: u32 = 0x8919;
    pub const GL_NO_ERROR: u32 = 0;
    pub const GL_CONTEXT_LOST: u32 = 0x0507;
    pub const GL_GUILTY_CONTEXT_RESET: u32 = 0x8253;
    pub const GL_INNOCENT_CONTEXT_RESET: u32 = 0x8254;
    pub const GL_UNKNOWN_CONTEXT_RESET: u32 = 0x8255;
    pub const GL_SYNC_GPU_COMMANDS_COMPLETE: u32 = 0x9117;
    pub const GL_ALREADY_SIGNALED: u32 = 0x911A;
    pub const GL_CONDITION_SATISFIED: u32 = 0x911C;

    getError: *const fn () callconv(.c) u32,
    getGraphicsResetStatus: ?*const fn () callconv(.c) u32 = null,
    getString: *const fn (u32) callconv(.c) ?[*:0]const u8,
    getStringi: ?*const fn (u32, u32) callconv(.c) ?[*:0]const u8,
    getIntegerv: *const fn (u32, [*]i32) callconv(.c) void,
    isEnabled: *const fn (u32) callconv(.c) u8,
    enable: *const fn (u32) callconv(.c) void,
    disable: *const fn (u32) callconv(.c) void,
    viewport: *const fn (i32, i32, i32, i32) callconv(.c) void,
    scissor: *const fn (i32, i32, i32, i32) callconv(.c) void,
    clearColor: *const fn (f32, f32, f32, f32) callconv(.c) void,
    clear: *const fn (u32) callconv(.c) void,
    colorMask: *const fn (u8, u8, u8, u8) callconv(.c) void,
    flush: *const fn () callconv(.c) void,
    blendFuncSeparate: *const fn (u32, u32, u32, u32) callconv(.c) void,
    blendEquation: *const fn (u32) callconv(.c) void,
    pixelStorei: *const fn (u32, i32) callconv(.c) void,
    genBuffers: ?*const fn (i32, *u32) callconv(.c) void,
    deleteBuffers: ?*const fn (i32, *const u32) callconv(.c) void,
    bindBuffer: ?*const fn (u32, u32) callconv(.c) void,
    bufferData: ?*const fn (u32, isize, ?*const anyopaque, u32) callconv(.c) void,
    genSamplers: ?*const fn (i32, *u32) callconv(.c) void,
    deleteSamplers: ?*const fn (i32, *const u32) callconv(.c) void,
    samplerParameteri: ?*const fn (u32, u32, i32) callconv(.c) void,
    bindSampler: ?*const fn (u32, u32) callconv(.c) void,
    activeTexture: *const fn (u32) callconv(.c) void,
    genTextures: *const fn (i32, *u32) callconv(.c) void,
    bindTexture: *const fn (u32, u32) callconv(.c) void,
    deleteTextures: *const fn (i32, *const u32) callconv(.c) void,
    texImage2D: *const fn (u32, i32, i32, i32, i32, i32, u32, u32, ?*const anyopaque) callconv(.c) void,
    texSubImage2D: *const fn (u32, i32, i32, i32, i32, i32, u32, u32, ?*const anyopaque) callconv(.c) void,
    texParameteri: *const fn (u32, u32, i32) callconv(.c) void,
    genFramebuffers: *const fn (i32, *u32) callconv(.c) void,
    bindFramebuffer: *const fn (u32, u32) callconv(.c) void,
    deleteFramebuffers: *const fn (i32, *const u32) callconv(.c) void,
    checkFramebufferStatus: *const fn (u32) callconv(.c) u32,
    framebufferTexture2D: *const fn (u32, u32, u32, u32, i32) callconv(.c) void,
    framebufferRenderbuffer: *const fn (u32, u32, u32, u32) callconv(.c) void,
    blitFramebuffer: *const fn (i32, i32, i32, i32, i32, i32, i32, i32, u32, u32) callconv(.c) void,
    genRenderbuffers: *const fn (i32, *u32) callconv(.c) void,
    bindRenderbuffer: *const fn (u32, u32) callconv(.c) void,
    deleteRenderbuffers: *const fn (i32, *const u32) callconv(.c) void,
    renderbufferStorage: *const fn (u32, u32, i32, i32) callconv(.c) void,
    renderbufferStorageMultisample: ?*const fn (u32, i32, u32, i32, i32) callconv(.c) void,
    createShader: *const fn (u32) callconv(.c) u32,
    deleteShader: *const fn (u32) callconv(.c) void,
    shaderSource: *const fn (u32, i32, [*]const [*:0]const u8, ?[*]const i32) callconv(.c) void,
    compileShader: *const fn (u32) callconv(.c) void,
    getShaderiv: *const fn (u32, u32, *i32) callconv(.c) void,
    createProgram: *const fn () callconv(.c) u32,
    deleteProgram: *const fn (u32) callconv(.c) void,
    attachShader: *const fn (u32, u32) callconv(.c) void,
    linkProgram: *const fn (u32) callconv(.c) void,
    getProgramiv: *const fn (u32, u32, *i32) callconv(.c) void,
    useProgram: *const fn (u32) callconv(.c) void,
    getUniformLocation: *const fn (u32, [*:0]const u8) callconv(.c) i32,
    uniform1i: *const fn (i32, i32) callconv(.c) void,
    uniform1f: ?*const fn (i32, f32) callconv(.c) void,
    uniform2f: *const fn (i32, f32, f32) callconv(.c) void,
    uniform4f: *const fn (i32, f32, f32, f32, f32) callconv(.c) void,
    genVertexArrays: ?*const fn (i32, *u32) callconv(.c) void,
    bindVertexArray: ?*const fn (u32) callconv(.c) void,
    deleteVertexArrays: ?*const fn (i32, *const u32) callconv(.c) void,
    enableVertexAttribArray: ?*const fn (u32) callconv(.c) void,
    vertexAttribPointer: ?*const fn (u32, i32, u32, u8, i32, ?*const anyopaque) callconv(.c) void,
    vertexAttribIPointer: ?*const fn (u32, i32, u32, i32, ?*const anyopaque) callconv(.c) void,
    drawArrays: *const fn (u32, i32, i32) callconv(.c) void,
    readPixels: ?*const fn (i32, i32, i32, i32, u32, u32, [*]u8) callconv(.c) void = null,
    fenceSync: ?*const fn (u32, u32) callconv(.c) ?*anyopaque = null,
    clientWaitSync: ?*const fn (?*anyopaque, u32, u64) callconv(.c) u32 = null,
    deleteSync: ?*const fn (?*anyopaque) callconv(.c) void = null,
    eglImageTargetTexture2DOES: ?*const fn (u32, *anyopaque) callconv(.c) void,

    fn loadFn(comptime T: type, loader: ProcAddressFn, ctx: ?*anyopaque, name: [*:0]const u8) ?T {
        const ptr = loader(name, ctx) orelse return null;
        return @ptrCast(@alignCast(ptr));
    }

    pub fn load(loader: ProcAddressFn, ctx: ?*anyopaque) ?GlProcs {
        return .{
            .getError = loadFn(*const fn () callconv(.c) u32, loader, ctx, "glGetError") orelse return null,
            .getString = loadFn(*const fn (u32) callconv(.c) ?[*:0]const u8, loader, ctx, "glGetString") orelse return null,
            .getStringi = loadFn(*const fn (u32, u32) callconv(.c) ?[*:0]const u8, loader, ctx, "glGetStringi"),
            .getIntegerv = loadFn(*const fn (u32, [*]i32) callconv(.c) void, loader, ctx, "glGetIntegerv") orelse return null,
            .isEnabled = loadFn(*const fn (u32) callconv(.c) u8, loader, ctx, "glIsEnabled") orelse return null,
            .enable = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glEnable") orelse return null,
            .disable = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glDisable") orelse return null,
            .viewport = loadFn(*const fn (i32, i32, i32, i32) callconv(.c) void, loader, ctx, "glViewport") orelse return null,
            .scissor = loadFn(*const fn (i32, i32, i32, i32) callconv(.c) void, loader, ctx, "glScissor") orelse return null,
            .clearColor = loadFn(*const fn (f32, f32, f32, f32) callconv(.c) void, loader, ctx, "glClearColor") orelse return null,
            .clear = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glClear") orelse return null,
            .colorMask = loadFn(*const fn (u8, u8, u8, u8) callconv(.c) void, loader, ctx, "glColorMask") orelse return null,
            .flush = loadFn(*const fn () callconv(.c) void, loader, ctx, "glFlush") orelse return null,
            .blendFuncSeparate = loadFn(*const fn (u32, u32, u32, u32) callconv(.c) void, loader, ctx, "glBlendFuncSeparate") orelse return null,
            .blendEquation = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glBlendEquation") orelse return null,
            .pixelStorei = loadFn(*const fn (u32, i32) callconv(.c) void, loader, ctx, "glPixelStorei") orelse return null,
            .genBuffers = loadFn(*const fn (i32, *u32) callconv(.c) void, loader, ctx, "glGenBuffers"),
            .deleteBuffers = loadFn(*const fn (i32, *const u32) callconv(.c) void, loader, ctx, "glDeleteBuffers"),
            .bindBuffer = loadFn(*const fn (u32, u32) callconv(.c) void, loader, ctx, "glBindBuffer"),
            .bufferData = loadFn(*const fn (u32, isize, ?*const anyopaque, u32) callconv(.c) void, loader, ctx, "glBufferData"),
            .genSamplers = loadFn(*const fn (i32, *u32) callconv(.c) void, loader, ctx, "glGenSamplers"),
            .deleteSamplers = loadFn(*const fn (i32, *const u32) callconv(.c) void, loader, ctx, "glDeleteSamplers"),
            .samplerParameteri = loadFn(*const fn (u32, u32, i32) callconv(.c) void, loader, ctx, "glSamplerParameteri"),
            .bindSampler = loadFn(*const fn (u32, u32) callconv(.c) void, loader, ctx, "glBindSampler"),
            .activeTexture = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glActiveTexture") orelse return null,
            .genTextures = loadFn(*const fn (i32, *u32) callconv(.c) void, loader, ctx, "glGenTextures") orelse return null,
            .bindTexture = loadFn(*const fn (u32, u32) callconv(.c) void, loader, ctx, "glBindTexture") orelse return null,
            .deleteTextures = loadFn(*const fn (i32, *const u32) callconv(.c) void, loader, ctx, "glDeleteTextures") orelse return null,
            .texImage2D = loadFn(*const fn (u32, i32, i32, i32, i32, i32, u32, u32, ?*const anyopaque) callconv(.c) void, loader, ctx, "glTexImage2D") orelse return null,
            .texSubImage2D = loadFn(*const fn (u32, i32, i32, i32, i32, i32, u32, u32, ?*const anyopaque) callconv(.c) void, loader, ctx, "glTexSubImage2D") orelse return null,
            .texParameteri = loadFn(*const fn (u32, u32, i32) callconv(.c) void, loader, ctx, "glTexParameteri") orelse return null,
            .genFramebuffers = loadFn(*const fn (i32, *u32) callconv(.c) void, loader, ctx, "glGenFramebuffers") orelse return null,
            .bindFramebuffer = loadFn(*const fn (u32, u32) callconv(.c) void, loader, ctx, "glBindFramebuffer") orelse return null,
            .deleteFramebuffers = loadFn(*const fn (i32, *const u32) callconv(.c) void, loader, ctx, "glDeleteFramebuffers") orelse return null,
            .checkFramebufferStatus = loadFn(*const fn (u32) callconv(.c) u32, loader, ctx, "glCheckFramebufferStatus") orelse return null,
            .framebufferTexture2D = loadFn(*const fn (u32, u32, u32, u32, i32) callconv(.c) void, loader, ctx, "glFramebufferTexture2D") orelse return null,
            .framebufferRenderbuffer = loadFn(*const fn (u32, u32, u32, u32) callconv(.c) void, loader, ctx, "glFramebufferRenderbuffer") orelse return null,
            .blitFramebuffer = loadFn(*const fn (i32, i32, i32, i32, i32, i32, i32, i32, u32, u32) callconv(.c) void, loader, ctx, "glBlitFramebuffer") orelse return null,
            .genRenderbuffers = loadFn(*const fn (i32, *u32) callconv(.c) void, loader, ctx, "glGenRenderbuffers") orelse return null,
            .bindRenderbuffer = loadFn(*const fn (u32, u32) callconv(.c) void, loader, ctx, "glBindRenderbuffer") orelse return null,
            .deleteRenderbuffers = loadFn(*const fn (i32, *const u32) callconv(.c) void, loader, ctx, "glDeleteRenderbuffers") orelse return null,
            .renderbufferStorage = loadFn(*const fn (u32, u32, i32, i32) callconv(.c) void, loader, ctx, "glRenderbufferStorage") orelse return null,
            .renderbufferStorageMultisample = loadFn(*const fn (u32, i32, u32, i32, i32) callconv(.c) void, loader, ctx, "glRenderbufferStorageMultisample"),
            .createShader = loadFn(*const fn (u32) callconv(.c) u32, loader, ctx, "glCreateShader") orelse return null,
            .deleteShader = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glDeleteShader") orelse return null,
            .shaderSource = loadFn(*const fn (u32, i32, [*]const [*:0]const u8, ?[*]const i32) callconv(.c) void, loader, ctx, "glShaderSource") orelse return null,
            .compileShader = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glCompileShader") orelse return null,
            .getShaderiv = loadFn(*const fn (u32, u32, *i32) callconv(.c) void, loader, ctx, "glGetShaderiv") orelse return null,
            .createProgram = loadFn(*const fn () callconv(.c) u32, loader, ctx, "glCreateProgram") orelse return null,
            .deleteProgram = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glDeleteProgram") orelse return null,
            .attachShader = loadFn(*const fn (u32, u32) callconv(.c) void, loader, ctx, "glAttachShader") orelse return null,
            .linkProgram = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glLinkProgram") orelse return null,
            .getProgramiv = loadFn(*const fn (u32, u32, *i32) callconv(.c) void, loader, ctx, "glGetProgramiv") orelse return null,
            .useProgram = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glUseProgram") orelse return null,
            .getUniformLocation = loadFn(*const fn (u32, [*:0]const u8) callconv(.c) i32, loader, ctx, "glGetUniformLocation") orelse return null,
            .uniform1i = loadFn(*const fn (i32, i32) callconv(.c) void, loader, ctx, "glUniform1i") orelse return null,
            .uniform1f = loadFn(*const fn (i32, f32) callconv(.c) void, loader, ctx, "glUniform1f"),
            .uniform2f = loadFn(*const fn (i32, f32, f32) callconv(.c) void, loader, ctx, "glUniform2f") orelse return null,
            .uniform4f = loadFn(*const fn (i32, f32, f32, f32, f32) callconv(.c) void, loader, ctx, "glUniform4f") orelse return null,
            .genVertexArrays = loadFn(*const fn (i32, *u32) callconv(.c) void, loader, ctx, "glGenVertexArrays"),
            .bindVertexArray = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glBindVertexArray"),
            .deleteVertexArrays = loadFn(*const fn (i32, *const u32) callconv(.c) void, loader, ctx, "glDeleteVertexArrays"),
            .enableVertexAttribArray = loadFn(*const fn (u32) callconv(.c) void, loader, ctx, "glEnableVertexAttribArray"),
            .vertexAttribPointer = loadFn(*const fn (u32, i32, u32, u8, i32, ?*const anyopaque) callconv(.c) void, loader, ctx, "glVertexAttribPointer"),
            .vertexAttribIPointer = loadFn(*const fn (u32, i32, u32, i32, ?*const anyopaque) callconv(.c) void, loader, ctx, "glVertexAttribIPointer"),
            .drawArrays = loadFn(*const fn (u32, i32, i32) callconv(.c) void, loader, ctx, "glDrawArrays") orelse return null,
            .readPixels = loadFn(*const fn (i32, i32, i32, i32, u32, u32, [*]u8) callconv(.c) void, loader, ctx, "glReadPixels"),
            .fenceSync = loadFn(*const fn (u32, u32) callconv(.c) ?*anyopaque, loader, ctx, "glFenceSync"),
            .clientWaitSync = loadFn(*const fn (?*anyopaque, u32, u64) callconv(.c) u32, loader, ctx, "glClientWaitSync"),
            .deleteSync = loadFn(*const fn (?*anyopaque) callconv(.c) void, loader, ctx, "glDeleteSync"),
            .eglImageTargetTexture2DOES = loadFn(*const fn (u32, *anyopaque) callconv(.c) void, loader, ctx, "glEGLImageTargetTexture2DOES"),
            .getGraphicsResetStatus = loadFn(*const fn () callconv(.c) u32, loader, ctx, "glGetGraphicsResetStatus") orelse
                loadFn(*const fn () callconv(.c) u32, loader, ctx, "glGetGraphicsResetStatusKHR") orelse
                loadFn(*const fn () callconv(.c) u32, loader, ctx, "glGetGraphicsResetStatusEXT"),
        };
    }

    pub fn isGlesContext(self: GlProcs) bool {
        if (self.getString(GL_VERSION)) |ver_cstr| {
            return std.mem.find(u8, std.mem.span(ver_cstr), "OpenGL ES") != null;
        }
        return true;
    }

    pub fn hasExtension(self: GlProcs, needle: []const u8) bool {
        if (self.getStringi) |gsi| {
            var count: [1]i32 = .{0};
            self.getIntegerv(GL_NUM_EXTENSIONS, &count);
            var i: u32 = 0;
            const n: u32 = if (count[0] > 0) @intCast(count[0]) else 0;
            while (i < n) : (i += 1) {
                if (gsi(GL_EXTENSIONS, i)) |ext_cstr| {
                    if (std.mem.eql(u8, std.mem.span(ext_cstr), needle)) return true;
                }
            }
        }
        if (self.getString(GL_EXTENSIONS)) |all_cstr| {
            return hasToken(std.mem.span(all_cstr), needle);
        }
        return false;
    }
};

pub const EglProcs = struct {
    pub const EGL_NONE: i32 = 0x3038;
    pub const EGL_EXTENSIONS: i32 = 0x3055;
    pub const EGL_WIDTH: i32 = 0x3057;
    pub const EGL_HEIGHT: i32 = 0x3056;
    pub const EGL_NO_CONTEXT: ?*anyopaque = null;

    // EGL_EXT_image_dma_buf_import(_modifiers)
    pub const EGL_LINUX_DMA_BUF_EXT: u32 = 0x3270;
    pub const EGL_LINUX_DRM_FOURCC_EXT: i32 = 0x3271;
    pub const EGL_DMA_BUF_PLANE0_FD_EXT: i32 = 0x3272;
    pub const EGL_DMA_BUF_PLANE0_OFFSET_EXT: i32 = 0x3273;
    pub const EGL_DMA_BUF_PLANE0_PITCH_EXT: i32 = 0x3274;
    pub const EGL_DMA_BUF_PLANE1_FD_EXT: i32 = 0x3275;
    pub const EGL_DMA_BUF_PLANE1_OFFSET_EXT: i32 = 0x3276;
    pub const EGL_DMA_BUF_PLANE1_PITCH_EXT: i32 = 0x3277;
    pub const EGL_DMA_BUF_PLANE2_FD_EXT: i32 = 0x3278;
    pub const EGL_DMA_BUF_PLANE2_OFFSET_EXT: i32 = 0x3279;
    pub const EGL_DMA_BUF_PLANE2_PITCH_EXT: i32 = 0x327A;
    pub const EGL_DMA_BUF_PLANE3_FD_EXT: i32 = 0x3440;
    pub const EGL_DMA_BUF_PLANE3_OFFSET_EXT: i32 = 0x3441;
    pub const EGL_DMA_BUF_PLANE3_PITCH_EXT: i32 = 0x3442;
    pub const EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT: i32 = 0x3443;
    pub const EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT: i32 = 0x3444;
    pub const EGL_DMA_BUF_PLANE1_MODIFIER_LO_EXT: i32 = 0x3445;
    pub const EGL_DMA_BUF_PLANE1_MODIFIER_HI_EXT: i32 = 0x3446;
    pub const EGL_DMA_BUF_PLANE2_MODIFIER_LO_EXT: i32 = 0x3447;
    pub const EGL_DMA_BUF_PLANE2_MODIFIER_HI_EXT: i32 = 0x3448;
    pub const EGL_DMA_BUF_PLANE3_MODIFIER_LO_EXT: i32 = 0x3449;
    pub const EGL_DMA_BUF_PLANE3_MODIFIER_HI_EXT: i32 = 0x344A;
    pub const EGL_YUV_COLOR_SPACE_HINT_EXT: i32 = 0x327B;
    pub const EGL_ITU_REC601_EXT: i32 = 0x327F;
    pub const EGL_ITU_REC709_EXT: i32 = 0x3280;
    pub const EGL_ITU_REC2020_EXT: i32 = 0x3281;
    pub const EGL_SAMPLE_RANGE_HINT_EXT: i32 = 0x327C;
    pub const EGL_YUV_FULL_RANGE_EXT: i32 = 0x3282;
    pub const EGL_YUV_NARROW_RANGE_EXT: i32 = 0x3283;
    pub const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

    // EGL_ANDROID_image_native_buffer
    pub const EGL_NATIVE_BUFFER_ANDROID: u32 = 0x3140;

    // EGL_ANGLE_d3d_texture_client_buffer + EGL_EXT_device_query
    pub const EGL_DEVICE_EXT: i32 = 0x322C;
    pub const EGL_D3D11_DEVICE_ANGLE: i32 = 0x33A1;
    pub const EGL_D3D_TEXTURE_ANGLE: u32 = 0x33A3;
    pub const EGL_D3D11_TEXTURE_PLANE_ANGLE: i32 = 0x3492;
    pub const EGL_SUCCESS: i32 = 0x3000;
    pub const EGL_BAD_CONTEXT: i32 = 0x3006;
    pub const EGL_BAD_NATIVE_WINDOW: i32 = 0x300B;
    pub const EGL_BAD_SURFACE: i32 = 0x300D;
    pub const EGL_CONTEXT_LOST: i32 = 0x300E;

    // EGL_EXT_device_drm(_render_node) + EGL_ANDROID_native_fence_sync / EGL_KHR_wait_sync
    pub const EGL_DRM_RENDER_NODE_FILE_EXT: i32 = 0x3377;
    pub const EGL_SYNC_NATIVE_FENCE_ANDROID: u32 = 0x3144;
    pub const EGL_SYNC_NATIVE_FENCE_FD_ANDROID: i32 = 0x3145;
    pub const EGL_DRAW: i32 = 0x3059;
    pub const EGL_BUFFER_AGE_EXT: i32 = 0x313D;

    getError: ?*const fn () callconv(.c) i32 = null,
    getCurrentDisplay: ?*const fn () callconv(.c) ?*anyopaque = null,
    getCurrentSurface: ?*const fn (i32) callconv(.c) ?*anyopaque = null,
    querySurface: ?*const fn (?*anyopaque, ?*anyopaque, i32, *i32) callconv(.c) u32 = null,
    queryString: ?*const fn (?*anyopaque, i32) callconv(.c) ?[*:0]const u8 = null,
    createImageKHR: ?*const fn (?*anyopaque, ?*anyopaque, u32, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque = null,
    destroyImageKHR: ?*const fn (?*anyopaque, *anyopaque) callconv(.c) u32 = null,
    getNativeClientBufferANDROID: ?*const fn (*anyopaque) callconv(.c) ?*anyopaque = null,
    queryDisplayAttribEXT: ?*const fn (?*anyopaque, i32, *isize) callconv(.c) u32 = null,
    queryDeviceAttribEXT: ?*const fn (?*anyopaque, i32, *isize) callconv(.c) u32 = null,
    queryDeviceStringEXT: ?*const fn (?*anyopaque, i32) callconv(.c) ?[*:0]const u8 = null,
    createSyncKHR: ?*const fn (?*anyopaque, u32, ?[*]const i32) callconv(.c) ?*anyopaque = null,
    destroySyncKHR: ?*const fn (?*anyopaque, *anyopaque) callconv(.c) u32 = null,
    waitSyncKHR: ?*const fn (?*anyopaque, *anyopaque, u32) callconv(.c) u32 = null,

    fn loadFn(comptime T: type, loader: ProcAddressFn, ctx: ?*anyopaque, name: [*:0]const u8) ?T {
        const ptr = loader(name, ctx) orelse return null;
        return @ptrCast(@alignCast(ptr));
    }

    pub fn load(loader: ProcAddressFn, ctx: ?*anyopaque) EglProcs {
        return .{
            .getError = loadFn(*const fn () callconv(.c) i32, loader, ctx, "eglGetError"),
            .getCurrentDisplay = loadFn(*const fn () callconv(.c) ?*anyopaque, loader, ctx, "eglGetCurrentDisplay"),
            .getCurrentSurface = loadFn(*const fn (i32) callconv(.c) ?*anyopaque, loader, ctx, "eglGetCurrentSurface"),
            .querySurface = loadFn(*const fn (?*anyopaque, ?*anyopaque, i32, *i32) callconv(.c) u32, loader, ctx, "eglQuerySurface"),
            .queryString = loadFn(*const fn (?*anyopaque, i32) callconv(.c) ?[*:0]const u8, loader, ctx, "eglQueryString"),
            .createImageKHR = loadFn(*const fn (?*anyopaque, ?*anyopaque, u32, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque, loader, ctx, "eglCreateImageKHR"),
            .destroyImageKHR = loadFn(*const fn (?*anyopaque, *anyopaque) callconv(.c) u32, loader, ctx, "eglDestroyImageKHR"),
            .getNativeClientBufferANDROID = loadFn(*const fn (*anyopaque) callconv(.c) ?*anyopaque, loader, ctx, "eglGetNativeClientBufferANDROID"),
            .queryDisplayAttribEXT = loadFn(*const fn (?*anyopaque, i32, *isize) callconv(.c) u32, loader, ctx, "eglQueryDisplayAttribEXT"),
            .queryDeviceAttribEXT = loadFn(*const fn (?*anyopaque, i32, *isize) callconv(.c) u32, loader, ctx, "eglQueryDeviceAttribEXT"),
            .queryDeviceStringEXT = loadFn(*const fn (?*anyopaque, i32) callconv(.c) ?[*:0]const u8, loader, ctx, "eglQueryDeviceStringEXT"),
            .createSyncKHR = loadFn(*const fn (?*anyopaque, u32, ?[*]const i32) callconv(.c) ?*anyopaque, loader, ctx, "eglCreateSyncKHR"),
            .destroySyncKHR = loadFn(*const fn (?*anyopaque, *anyopaque) callconv(.c) u32, loader, ctx, "eglDestroySyncKHR"),
            .waitSyncKHR = loadFn(*const fn (?*anyopaque, *anyopaque, u32) callconv(.c) u32, loader, ctx, "eglWaitSyncKHR"),
        };
    }

    pub fn hasExtension(self: EglProcs, egl_display: ?*anyopaque, needle: []const u8) bool {
        const qs = self.queryString orelse return false;
        const dpy = egl_display orelse (if (self.getCurrentDisplay) |gcd| gcd() else null) orelse return false;
        const all_cstr = qs(dpy, EGL_EXTENSIONS) orelse return false;
        return hasToken(std.mem.span(all_cstr), needle);
    }

    pub fn queryCurrentBufferAge(self: EglProcs, egl_display: ?*anyopaque) ?i32 {
        const gcs = self.getCurrentSurface orelse return null;
        const qs = self.querySurface orelse return null;
        const dpy = egl_display orelse (if (self.getCurrentDisplay) |gcd| gcd() else null) orelse return null;
        if (!self.hasExtension(dpy, "EGL_EXT_buffer_age")) return null;
        const surf = gcs(EGL_DRAW) orelse return null;
        var age: i32 = 0;
        if (qs(dpy, surf, EGL_BUFFER_AGE_EXT, &age) == 0 or age < 0) return null;
        return age;
    }

    pub fn queryAngleD3D11Device(self: EglProcs, egl_display: ?*anyopaque) ?*anyopaque {
        const qda = self.queryDisplayAttribEXT orelse return null;
        const qdev = self.queryDeviceAttribEXT orelse return null;
        const dpy = egl_display orelse (if (self.getCurrentDisplay) |gcd| gcd() else null) orelse return null;
        var egl_dev: isize = 0;
        if (qda(dpy, EGL_DEVICE_EXT, &egl_dev) == 0 or egl_dev == 0) return null;
        var d3d_dev: isize = 0;
        if (qdev(@ptrFromInt(@as(usize, @bitCast(egl_dev))), EGL_D3D11_DEVICE_ANGLE, &d3d_dev) == 0 or d3d_dev == 0) {
            return null;
        }
        return @ptrFromInt(@as(usize, @bitCast(d3d_dev)));
    }

    fn queryDrmRenderNodePath(self: EglProcs, egl_display: ?*anyopaque) ?[*:0]const u8 {
        const qda = self.queryDisplayAttribEXT orelse return null;
        const qds = self.queryDeviceStringEXT orelse return null;
        const dpy = egl_display orelse (if (self.getCurrentDisplay) |gcd| gcd() else null) orelse return null;
        var egl_dev: isize = 0;
        if (qda(dpy, EGL_DEVICE_EXT, &egl_dev) == 0 or egl_dev == 0) return null;
        const dev: *anyopaque = @ptrFromInt(@as(usize, @bitCast(egl_dev)));
        const dev_exts_cstr = qds(dev, EGL_EXTENSIONS) orelse return null;
        const dev_exts = std.mem.span(dev_exts_cstr);
        if (!hasToken(dev_exts, "EGL_EXT_device_drm_render_node") and !hasToken(dev_exts, "EGL_EXT_device_drm")) {
            return null;
        }
        return qds(dev, EGL_DRM_RENDER_NODE_FILE_EXT);
    }

    fn queryDrmRenderNodeDev(self: EglProcs, egl_display: ?*anyopaque) ?u64 {
        if (comptime builtin.target.os.tag != .linux) return null;
        const path = self.queryDrmRenderNodePath(egl_display) orelse return null;
        var st: std.os.linux.Statx = std.mem.zeroes(std.os.linux.Statx);
        const rc = std.os.linux.statx(std.os.linux.AT.FDCWD, path, 0, std.os.linux.STATX.BASIC_STATS, &st);
        if (@as(isize, @bitCast(rc)) < 0) return null;
        return ext.makedev(st.rdev_major, st.rdev_minor);
    }
};

/// Rendering-device identity for producer-side same-GPU checks: Windows ANGLE D3D11 adapter LUID,
/// Linux DRM render node `st_rdev`.
pub fn queryImportInfo(egl: EglProcs, egl_display: ?*anyopaque, caps: ext.ImportCaps) ext.ImportInfo {
    var info = ext.ImportInfo{ .caps = caps };
    if (comptime builtin.target.os.tag == .windows) {
        if (egl.queryAngleD3D11Device(egl_display)) |d3d_dev| {
            info.adapter_luid = win_d3d11.queryAdapterLuid(d3d_dev);
        }
    } else {
        info.drm_render_node_dev = egl.queryDrmRenderNodeDev(egl_display);
    }
    return info;
}

pub fn rejectDmabuf(reg: ?*ext.ExternalTextureRegistry, stream: ext.ExternalStreamId) void {
    if (reg) |r| r.markDmabufRejected(stream);
}

fn hasToken(haystack: []const u8, needle: []const u8) bool {
    var it = std.mem.tokenizeAny(u8, haystack, " \t\r\n");
    while (it.next()) |tok| {
        if (std.mem.eql(u8, tok, needle)) return true;
    }
    return false;
}

/// Probe runtime GLES + EGL extension strings and report zero-copy `ImportCaps`.
pub fn detectImportCaps(gl: GlProcs, egl: EglProcs, egl_display: ?*anyopaque) ext.ImportCaps {
    var caps: ext.ImportCaps = .{
        .nv12 = true,
        .p010 = true,
        .rgba16f = true,
    };
    const has_egl_image = egl.createImageKHR != null and egl.destroyImageKHR != null and gl.eglImageTargetTexture2DOES != null;
    if (!has_egl_image) return caps;

    const has_oes_ext = gl.hasExtension("GL_OES_EGL_image_external_essl3") or
        gl.hasExtension("GL_OES_EGL_image_external");

    if (has_oes_ext and egl.hasExtension(egl_display, "EGL_EXT_image_dma_buf_import")) {
        caps.dmabuf = true;
        caps.nv12 = true;
        caps.p010 = true;
        caps.rgba16f = true;
    }
    if (has_oes_ext and egl.getNativeClientBufferANDROID != null and
        egl.hasExtension(egl_display, "EGL_ANDROID_image_native_buffer"))
    {
        caps.ahardware_buffer = true;
        caps.nv12 = true;
        caps.p010 = true;
        caps.rgba16f = true;
    }
    if (builtin.target.os.tag == .windows) {
        if (egl.hasExtension(egl_display, "EGL_ANGLE_d3d_texture_client_buffer") and
            egl.queryAngleD3D11Device(egl_display) != null)
        {
            caps.dxgi_shared = true;
            caps.nv12 = true;
            caps.p010 = true;
            caps.rgba16f = true;
        }
    }
    return caps;
}

// ---- Windows D3D11 Shared Handle + IDXGIKeyedMutex Minimal COM Shim ---------

pub const dmabuf_egl_attrs_len: usize = 6 + 4 * 10 + 4 + 1;

fn buildDmabufEglAttrs(
    width: u32,
    height: u32,
    dma: @FieldType(ext.PlatformBuffer, "dmabuf"),
    color_space: geom.ColorSpace,
    has_mod: bool,
    attrs: *[dmabuf_egl_attrs_len]i32,
) usize {
    var n: usize = 0;
    attrs[n] = EglProcs.EGL_WIDTH;
    attrs[n + 1] = @intCast(width);
    attrs[n + 2] = EglProcs.EGL_HEIGHT;
    attrs[n + 3] = @intCast(height);
    attrs[n + 4] = EglProcs.EGL_LINUX_DRM_FOURCC_EXT;
    attrs[n + 5] = @bitCast(dma.fourcc);
    n += 6;

    const fd_keys = [4]i32{
        EglProcs.EGL_DMA_BUF_PLANE0_FD_EXT,
        EglProcs.EGL_DMA_BUF_PLANE1_FD_EXT,
        EglProcs.EGL_DMA_BUF_PLANE2_FD_EXT,
        EglProcs.EGL_DMA_BUF_PLANE3_FD_EXT,
    };
    const off_keys = [4]i32{
        EglProcs.EGL_DMA_BUF_PLANE0_OFFSET_EXT,
        EglProcs.EGL_DMA_BUF_PLANE1_OFFSET_EXT,
        EglProcs.EGL_DMA_BUF_PLANE2_OFFSET_EXT,
        EglProcs.EGL_DMA_BUF_PLANE3_OFFSET_EXT,
    };
    const pitch_keys = [4]i32{
        EglProcs.EGL_DMA_BUF_PLANE0_PITCH_EXT,
        EglProcs.EGL_DMA_BUF_PLANE1_PITCH_EXT,
        EglProcs.EGL_DMA_BUF_PLANE2_PITCH_EXT,
        EglProcs.EGL_DMA_BUF_PLANE3_PITCH_EXT,
    };
    const mod_lo_keys = [4]i32{
        EglProcs.EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,
        EglProcs.EGL_DMA_BUF_PLANE1_MODIFIER_LO_EXT,
        EglProcs.EGL_DMA_BUF_PLANE2_MODIFIER_LO_EXT,
        EglProcs.EGL_DMA_BUF_PLANE3_MODIFIER_LO_EXT,
    };
    const mod_hi_keys = [4]i32{
        EglProcs.EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,
        EglProcs.EGL_DMA_BUF_PLANE1_MODIFIER_HI_EXT,
        EglProcs.EGL_DMA_BUF_PLANE2_MODIFIER_HI_EXT,
        EglProcs.EGL_DMA_BUF_PLANE3_MODIFIER_HI_EXT,
    };

    var pi: usize = 0;
    while (pi < dma.plane_count) : (pi += 1) {
        attrs[n] = fd_keys[pi];
        attrs[n + 1] = dma.planes[pi].fd;
        attrs[n + 2] = off_keys[pi];
        attrs[n + 3] = @intCast(dma.planes[pi].offset);
        attrs[n + 4] = pitch_keys[pi];
        attrs[n + 5] = @intCast(dma.planes[pi].stride);
        n += 6;
        if (has_mod) {
            attrs[n] = mod_lo_keys[pi];
            attrs[n + 1] = @bitCast(@as(u32, @truncate(dma.modifier)));
            attrs[n + 2] = mod_hi_keys[pi];
            attrs[n + 3] = @bitCast(@as(u32, @truncate(dma.modifier >> 32)));
            n += 4;
        }
    }
    if (dma.format == .nv12 or dma.format == .p010) {
        attrs[n] = EglProcs.EGL_YUV_COLOR_SPACE_HINT_EXT;
        attrs[n + 1] = switch (color_space.matrix) {
            .bt601 => EglProcs.EGL_ITU_REC601_EXT,
            .bt2020_ncl => EglProcs.EGL_ITU_REC2020_EXT,
            .bt709 => EglProcs.EGL_ITU_REC709_EXT,
        };
        attrs[n + 2] = EglProcs.EGL_SAMPLE_RANGE_HINT_EXT;
        attrs[n + 3] = if (color_space.range == .full) EglProcs.EGL_YUV_FULL_RANGE_EXT else EglProcs.EGL_YUV_NARROW_RANGE_EXT;
        n += 4;
    }
    attrs[n] = EglProcs.EGL_NONE;
    return n;
}

const win_d3d11 = struct {
    const GUID = extern struct {
        Data1: u32,
        Data2: u16,
        Data3: u16,
        Data4: [8]u8,
    };

    // Verified against mingw-w64 d3d11_1.h / d3d11.h / dxgi.h:
    //   ID3D11Device1Vtbl[0]  = QueryInterface
    //   ID3D11Device1Vtbl[2]  = Release
    //   ID3D11Device1Vtbl[48] = OpenSharedResource1
    //   IDXGIKeyedMutexVtbl[0] = QueryInterface
    //   IDXGIKeyedMutexVtbl[2] = Release
    //   IDXGIKeyedMutexVtbl[8] = AcquireSync
    //   IDXGIKeyedMutexVtbl[9] = ReleaseSync
    //   IDXGIDeviceVtbl[7]   = GetAdapter
    //   IDXGIAdapterVtbl[8]  = GetDesc
    const IID_IDXGIDevice = GUID{
        .Data1 = 0x54ec77fa,
        .Data2 = 0x1377,
        .Data3 = 0x44e6,
        .Data4 = .{ 0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c },
    };
    const IID_ID3D11Device1 = GUID{
        .Data1 = 0xa04bfb29,
        .Data2 = 0x08ef,
        .Data3 = 0x43d6,
        .Data4 = .{ 0xa4, 0x9c, 0xa9, 0xbd, 0xbd, 0xcb, 0xe6, 0x86 },
    };
    const IID_ID3D11Texture2D = GUID{
        .Data1 = 0x6f15aaf2,
        .Data2 = 0xd208,
        .Data3 = 0x4e89,
        .Data4 = .{ 0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c },
    };
    const IID_IDXGIKeyedMutex = GUID{
        .Data1 = 0x9d8e1289,
        .Data2 = 0xd7b3,
        .Data3 = 0x465f,
        .Data4 = .{ 0x81, 0x26, 0x25, 0x0e, 0x34, 0x9a, 0xf8, 0x5d },
    };
    const DXGI_SHARED_RESOURCE_READ: u32 = 0x8000_0000;

    const ComObj = extern struct {
        vtbl: [*]const *const anyopaque,
    };

    const QueryInterfaceFn = *const fn (*ComObj, *const GUID, *?*anyopaque) callconv(.winapi) i32;
    const ReleaseFn = *const fn (*ComObj) callconv(.winapi) u32;
    const OpenSharedResource1Fn = *const fn (*ComObj, *anyopaque, *const GUID, *?*anyopaque) callconv(.winapi) i32;
    const AcquireSyncFn = *const fn (*ComObj, u64, u32) callconv(.winapi) i32;
    const ReleaseSyncFn = *const fn (*ComObj, u64) callconv(.winapi) i32;

    const OpenedDxgiTexture = struct {
        tex: *ComObj,
        mutex: ?*ComObj = null,

        fn acquire(self: OpenedDxgiTexture) bool {
            const m = self.mutex orelse return true;
            const fn_ptr: AcquireSyncFn = @ptrCast(@alignCast(m.vtbl[8]));
            // Bounded 16ms timeout prevents a hung producer process from deadlocking the raster thread.
            return fn_ptr(m, 0, 16) == 0;
        }

        fn releaseSync(self: OpenedDxgiTexture) void {
            const m = self.mutex orelse return;
            const fn_ptr: ReleaseSyncFn = @ptrCast(@alignCast(m.vtbl[9]));
            _ = fn_ptr(m, 0);
        }

        fn close(self: OpenedDxgiTexture) void {
            if (self.mutex) |m| {
                const rel: ReleaseFn = @ptrCast(@alignCast(m.vtbl[2]));
                _ = rel(m);
            }
            const rel_tex: ReleaseFn = @ptrCast(@alignCast(self.tex.vtbl[2]));
            _ = rel_tex(self.tex);
        }
    };

    const DXGI_ADAPTER_DESC = extern struct {
        Description: [128]u16,
        VendorId: u32,
        DeviceId: u32,
        SubSysId: u32,
        Revision: u32,
        DedicatedVideoMemory: usize,
        DedicatedSystemMemory: usize,
        SharedSystemMemory: usize,
        AdapterLuid: [8]u8,
    };

    fn queryAdapterLuid(raw_d3d11_dev: *anyopaque) ?[8]u8 {
        if (comptime builtin.target.os.tag != .windows) return null;
        const dev: *ComObj = @ptrCast(@alignCast(raw_d3d11_dev));
        const qi: QueryInterfaceFn = @ptrCast(@alignCast(dev.vtbl[0]));
        var dxgi_dev_raw: ?*anyopaque = null;
        if (qi(dev, &IID_IDXGIDevice, &dxgi_dev_raw) < 0 or dxgi_dev_raw == null) return null;
        const dxgi_dev: *ComObj = @ptrCast(@alignCast(dxgi_dev_raw.?));
        defer {
            const rel: ReleaseFn = @ptrCast(@alignCast(dxgi_dev.vtbl[2]));
            _ = rel(dxgi_dev);
        }

        const get_adapter: *const fn (*ComObj, *?*ComObj) callconv(.winapi) i32 = @ptrCast(@alignCast(dxgi_dev.vtbl[7]));
        var adapter: ?*ComObj = null;
        if (get_adapter(dxgi_dev, &adapter) < 0 or adapter == null) return null;
        defer {
            const rel: ReleaseFn = @ptrCast(@alignCast(adapter.?.vtbl[2]));
            _ = rel(adapter.?);
        }
        const get_desc: *const fn (*ComObj, *DXGI_ADAPTER_DESC) callconv(.winapi) i32 = @ptrCast(@alignCast(adapter.?.vtbl[8]));
        var desc: DXGI_ADAPTER_DESC = undefined;
        if (get_desc(adapter.?, &desc) < 0) return null;
        return desc.AdapterLuid;
    }

    fn openSharedTexture(raw_d3d11_dev: *anyopaque, nt_handle: *anyopaque, want_keyed_mutex: bool) ?OpenedDxgiTexture {
        if (comptime builtin.target.os.tag != .windows) return null;
        const base_dev: *ComObj = @ptrCast(@alignCast(raw_d3d11_dev));
        const qi: QueryInterfaceFn = @ptrCast(@alignCast(base_dev.vtbl[0]));

        var dev1_raw: ?*anyopaque = null;
        if (qi(base_dev, &IID_ID3D11Device1, &dev1_raw) < 0 or dev1_raw == null) return null;
        const dev1: *ComObj = @ptrCast(@alignCast(dev1_raw.?));
        defer {
            const rel: ReleaseFn = @ptrCast(@alignCast(dev1.vtbl[2]));
            _ = rel(dev1);
        }

        const open1: OpenSharedResource1Fn = @ptrCast(@alignCast(dev1.vtbl[48]));
        var tex_raw: ?*anyopaque = null;
        if (open1(dev1, nt_handle, &IID_ID3D11Texture2D, &tex_raw) < 0 or tex_raw == null) return null;
        const tex: *ComObj = @ptrCast(@alignCast(tex_raw.?));

        var mutex_obj: ?*ComObj = null;
        if (want_keyed_mutex) {
            const tex_qi: QueryInterfaceFn = @ptrCast(@alignCast(tex.vtbl[0]));
            var mtx_raw: ?*anyopaque = null;
            if (tex_qi(tex, &IID_IDXGIKeyedMutex, &mtx_raw) >= 0 and mtx_raw != null) {
                mutex_obj = @ptrCast(@alignCast(mtx_raw.?));
            } else {
                const rel_tex: ReleaseFn = @ptrCast(@alignCast(tex.vtbl[2]));
                _ = rel_tex(tex);
                return null;
            }
        }
        return .{ .tex = tex, .mutex = mutex_obj };
    }
};

// ---- ESSL 3.00 / 1.00 Shaders for Video & UI Backing Compositing ------------

const kQuadVertexBody: [:0]const u8 =
    \\uniform vec2 u_viewport;
    \\uniform vec4 u_dst_rect;
    \\out vec2 v_uv;
    \\void main() {
    \\  const vec2 corners[6] = vec2[6](
    \\    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
    \\    vec2(0.0, 1.0), vec2(1.0, 0.0), vec2(1.0, 1.0)
    \\  );
    \\  vec2 c = corners[gl_VertexID];
    \\  vec2 px = u_dst_rect.xy + c * u_dst_rect.zw;
    \\  vec2 ndc = vec2((px.x / u_viewport.x) * 2.0 - 1.0, 1.0 - (px.y / u_viewport.y) * 2.0);
    \\  gl_Position = vec4(ndc, 0.0, 1.0);
    \\  v_uv = c;
    \\}
;

const kColorMathGlsl: [:0]const u8 =
    \\float zrSrgbToLinear1(float c) {
    \\  float a = abs(c);
    \\  float lin = (a <= 0.04045) ? (a / 12.92) : pow((a + 0.055) / 1.055, 2.4);
    \\  return (c < 0.0) ? -lin : lin;
    \\}
    \\float zrLinearToSrgb1(float l) {
    \\  float a = abs(l);
    \\  float enc = (a <= 0.0031308) ? (a * 12.92) : (1.055 * pow(a, 1.0 / 2.4) - 0.055);
    \\  return (l < 0.0) ? -enc : enc;
    \\}
    \\float zrPqToLinear1(float e, float white_nits) {
    \\  float v = clamp(e, 0.0, 1.0);
    \\  if (v <= 0.0) return 0.0;
    \\  float vp = pow(v, 1.0 / 78.84375);
    \\  float num = max(vp - 0.8359375, 0.0);
    \\  float den = max(18.8515625 - 18.6875 * vp, 1e-6);
    \\  float l_norm = pow(num / den, 1.0 / 0.1593017578125);
    \\  return (l_norm * 10000.0) / max(white_nits, 80.0);
    \\}
    \\float zrLinearToPq1(float l, float white_nits) {
    \\  if (l <= 0.0) return 0.0;
    \\  float y = clamp((l * max(white_nits, 80.0)) / 10000.0, 0.0, 1.0);
    \\  float ym = pow(y, 0.1593017578125);
    \\  return pow((0.8359375 + 18.8515625 * ym) / (1.0 + 18.6875 * ym), 78.84375);
    \\}
    \\float zrHlgInvOetf1(float e) {
    \\  float v = clamp(e, 0.0, 1.0);
    \\  return (v <= 0.5) ? ((v * v) / 3.0) : ((exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12.0);
    \\}
    \\float zrHlgOetf1(float s) {
    \\  float v = clamp(s, 0.0, 1.0);
    \\  return (v <= (1.0 / 12.0)) ? sqrt(3.0 * v) : (0.17883277 * log(12.0 * v - 0.28466892) + 0.55991073);
    \\}
    \\vec3 zrDecodeTransfer(vec3 v, int xfer, float white_nits) {
    \\  if (xfer == 1) return v;
    \\  if (xfer == 2) {
    \\    return vec3(zrPqToLinear1(v.r, white_nits), zrPqToLinear1(v.g, white_nits), zrPqToLinear1(v.b, white_nits));
    \\  }
    \\  if (xfer == 3) {
    \\    vec3 s = vec3(zrHlgInvOetf1(v.r), zrHlgInvOetf1(v.g), zrHlgInvOetf1(v.b));
    \\    float ys = max(0.2627 * s.r + 0.6780 * s.g + 0.0593 * s.b, 1e-6);
    \\    float ootf = pow(ys, 0.2) * (1000.0 / max(white_nits, 80.0));
    \\    return s * ootf;
    \\  }
    \\  return vec3(zrSrgbToLinear1(v.r), zrSrgbToLinear1(v.g), zrSrgbToLinear1(v.b));
    \\}
    \\vec3 zrEncodeTransfer(vec3 lin, int xfer, float white_nits) {
    \\  if (xfer == 1) return lin;
    \\  if (xfer == 2) {
    \\    return vec3(zrLinearToPq1(lin.r, white_nits), zrLinearToPq1(lin.g, white_nits), zrLinearToPq1(lin.b, white_nits));
    \\  }
    \\  if (xfer == 3) {
    \\    float scale = max(white_nits, 80.0) / 1000.0;
    \\    vec3 d = max(lin * scale, vec3(0.0));
    \\    float yd = 0.2627 * d.r + 0.6780 * d.g + 0.0593 * d.b;
    \\    if (yd <= 1e-7) return vec3(0.0);
    \\    float inv_ootf = pow(yd, -0.2 / 1.2);
    \\    return vec3(zrHlgOetf1(d.r * inv_ootf), zrHlgOetf1(d.g * inv_ootf), zrHlgOetf1(d.b * inv_ootf));
    \\  }
    \\  return vec3(zrLinearToSrgb1(lin.r), zrLinearToSrgb1(lin.g), zrLinearToSrgb1(lin.b));
    \\}
    \\vec3 zrToneMapHdrToSdr(vec3 rgb) {
    \\  vec3 c = max(rgb, vec3(0.0));
    \\  float m = max(c.r, max(c.g, c.b));
    \\  if (m <= 0.75) return c;
    \\  float mapped = 0.75 + 0.25 * ((m - 0.75) / (m - 0.5));
    \\  return c * (mapped / m);
    \\}
    \\vec3 zrConvertGamut(vec3 c, int src_p, int dst_p) {
    \\  int s = (src_p == 1) ? 0 : src_p;
    \\  int d = (dst_p == 1) ? 0 : dst_p;
    \\  if (s == d) return c;
    \\  vec3 b = c;
    \\  if (s == 2) {
    \\    b = vec3(
    \\      1.2249401 * c.r - 0.2249402 * c.g,
    \\     -0.0420569 * c.r + 1.0420571 * c.g,
    \\     -0.0196376 * c.r - 0.0786361 * c.g + 1.0982735 * c.b
    \\    );
    \\  } else if (s == 3) {
    \\    b = vec3(
    \\      1.6604910 * c.r - 0.5876411 * c.g - 0.0728499 * c.b,
    \\     -0.1245505 * c.r + 1.1328999 * c.g - 0.0083494 * c.b,
    \\     -0.0181508 * c.r - 0.1005789 * c.g + 1.1187297 * c.b
    \\    );
    \\  }
    \\  if (d == 2) {
    \\    return vec3(
    \\      0.8224621 * b.r + 0.1775380 * b.g,
    \\      0.0331941 * b.r + 0.9668058 * b.g,
    \\      0.0170827 * b.r + 0.0723974 * b.g + 0.9105199 * b.b
    \\    );
    \\  }
    \\  if (d == 3) {
    \\    return vec3(
    \\      0.6274040 * b.r + 0.3292820 * b.g + 0.0433136 * b.b,
    \\      0.0690970 * b.r + 0.9195400 * b.g + 0.0113612 * b.b,
    \\      0.0163916 * b.r + 0.0880132 * b.g + 0.8955950 * b.b
    \\    );
    \\  }
    \\  return b;
    \\}
    \\vec3 zrMapVideoColor(vec3 rgb_enc, int src_p, int src_t, int dst_p, int dst_t, float white_nits, float headroom) {
    \\  if (src_p <= 1 && dst_p <= 1 && src_t == 0 && dst_t == 0 && headroom <= 1.001 &&
    \\      rgb_enc.r >= 0.0 && rgb_enc.r <= 1.0 &&
    \\      rgb_enc.g >= 0.0 && rgb_enc.g <= 1.0 &&
    \\      rgb_enc.b >= 0.0 && rgb_enc.b <= 1.0) {
    \\    return rgb_enc;
    \\  }
    \\  vec3 in_c = (src_t == 2 || src_t == 3) ? clamp(rgb_enc, vec3(0.0), vec3(1.0)) : rgb_enc;
    \\  vec3 lin = zrDecodeTransfer(in_c, src_t, white_nits);
    \\  vec3 dst_lin = zrConvertGamut(lin, src_p, dst_p);
    \\  if (headroom <= 1.001 && (src_t == 2 || src_t == 3 || (src_t == 1 && max(dst_lin.r, max(dst_lin.g, dst_lin.b)) > 1.01))) {
    \\    dst_lin = zrToneMapHdrToSdr(dst_lin);
    \\  }
    \\  dst_lin = clamp(dst_lin, vec3(0.0), vec3(max(headroom, 1.0)));
    \\  if (dst_t == 1) return dst_lin;
    \\  return clamp(zrEncodeTransfer(dst_lin, dst_t, white_nits), vec3(0.0), vec3(1.0));
    \\}
;

const kPlanarFragmentBody: [:0]const u8 =
    \\in vec2 v_uv;
    \\out vec4 out_color;
    \\uniform vec2 u_viewport;
    \\uniform vec4 u_clip_rect;
    \\uniform vec4 u_radii;
    \\uniform int u_mode;
    \\uniform int u_color_matrix;
    \\uniform int u_full_range;
    \\uniform int u_rotation;
    \\uniform int u_mirror_x;
    \\uniform int u_swizzle_rb;
    \\uniform int u_src_primaries;
    \\uniform int u_src_transfer;
    \\uniform int u_dst_primaries;
    \\uniform int u_dst_transfer;
    \\uniform int u_backing_linear;
    \\uniform float u_sdr_white_nits;
    \\uniform float u_max_headroom;
    \\uniform float u_p010_scale;
    \\uniform int u_alpha_layout;
    \\uniform vec4 u_rgb_rect;
    \\uniform vec4 u_alpha_rect;
    \\uniform vec2 u_tex_size;
    \\uniform sampler2D u_tex0;
    \\uniform sampler2D u_tex1;
    \\
++ kColorMathGlsl ++
    \\
    \\float rrectSdf(vec2 p, vec4 clip_rect, vec4 radii) {
    \\  vec2 half_sz = clip_rect.zw * 0.5;
    \\  vec2 center = clip_rect.xy + half_sz;
    \\  vec2 q = p - center;
    \\  float r = (q.y < 0.0)
    \\              ? ((q.x < 0.0) ? radii.x : radii.y)
    \\              : ((q.x >= 0.0) ? radii.z : radii.w);
    \\  r = min(r, min(half_sz.x, half_sz.y));
    \\  vec2 d = abs(q) - half_sz + r;
    \\  return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - r;
    \\}
    \\
    \\void main() {
    \\  if (u_mode == 2) {
    \\    vec4 c = texture(u_tex0, vec2(v_uv.x, 1.0 - v_uv.y));
    \\    if (u_backing_linear != 0 && u_dst_transfer != 1) {
    \\      float a = clamp(c.a, 0.0, 1.0);
    \\      if (a <= 1e-5) {
    \\        out_color = vec4(0.0);
    \\      } else {
    \\        vec3 s_lin = max(vec3(0.0), c.rgb / a);
    \\        vec3 enc = clamp(zrEncodeTransfer(s_lin, u_dst_transfer, u_sdr_white_nits), vec3(0.0), vec3(1.0));
    \\        out_color = vec4(enc * a, a);
    \\      }
    \\      return;
    \\    }
    \\    out_color = c;
    \\    return;
    \\  }
    \\  vec2 frag_px = vec2(gl_FragCoord.x, u_viewport.y - gl_FragCoord.y);
    \\  float cov = clamp(0.5 - rrectSdf(frag_px, u_clip_rect, u_radii), 0.0, 1.0);
    \\  if (cov <= 0.0) {
    \\    out_color = vec4(0.0);
    \\    return;
    \\  }
    \\  vec2 u0 = v_uv;
    \\  if (u_mirror_x != 0) u0.x = 1.0 - u0.x;
    \\  vec2 uv = u0;
    \\  if (u_rotation == 90) uv = vec2(u0.y, 1.0 - u0.x);
    \\  else if (u_rotation == 180) uv = vec2(1.0 - u0.x, 1.0 - u0.y);
    \\  else if (u_rotation == 270) uv = vec2(1.0 - u0.y, u0.x);
    \\  bool is_split = (u_alpha_layout >= 1 && u_alpha_layout <= 4);
    \\  vec2 tsz = max(u_tex_size, vec2(1.0));
    \\  vec2 uv_rgb = uv;
    \\  vec2 uv_chroma = uv;
    \\  vec2 uv_a = uv;
    \\  if (is_split) {
    \\    vec2 h0 = min(vec2(0.5) / tsz, u_rgb_rect.zw * 0.5);
    \\    vec2 hc = min(vec2(1.0) / tsz, u_rgb_rect.zw * 0.5);
    \\    vec2 ha = min(vec2(0.5) / tsz, u_alpha_rect.zw * 0.5);
    \\    uv_rgb = clamp(u_rgb_rect.xy + uv * u_rgb_rect.zw, u_rgb_rect.xy + h0, u_rgb_rect.xy + u_rgb_rect.zw - h0);
    \\    uv_chroma = clamp(u_rgb_rect.xy + uv * u_rgb_rect.zw, u_rgb_rect.xy + hc, u_rgb_rect.xy + u_rgb_rect.zw - hc);
    \\    uv_a = clamp(u_alpha_rect.xy + uv * u_alpha_rect.zw, u_alpha_rect.xy + ha, u_alpha_rect.xy + u_alpha_rect.zw - ha);
    \\  }
    \\  if (u_mode == 0) {
    \\    vec4 c = texture(u_tex0, uv_rgb);
    \\    if (u_alpha_layout == 5) {
    \\      float a_in = clamp(c.a, 0.0, 1.0);
    \\      vec3 raw_pm = (u_swizzle_rb != 0) ? c.bgr : c.rgb;
    \\      if (u_src_primaries <= 1 && u_dst_primaries <= 1 && u_src_transfer == 0 && u_dst_transfer == 0 && u_max_headroom <= 1.001) {
    \\        out_color = vec4(raw_pm * cov, a_in * cov);
    \\        return;
    \\      }
    \\      vec3 straight = (a_in > 1e-5) ? (raw_pm / a_in) : vec3(0.0);
    \\      vec3 mapped_pm = zrMapVideoColor(straight, u_src_primaries, u_src_transfer, u_dst_primaries, u_dst_transfer, u_sdr_white_nits, u_max_headroom);
    \\      float a = a_in * cov;
    \\      out_color = vec4(mapped_pm * a, a);
    \\      return;
    \\    }
    \\    vec3 raw_rgb = (u_swizzle_rb != 0) ? c.bgr : c.rgb;
    \\    vec3 mapped = zrMapVideoColor(raw_rgb, u_src_primaries, u_src_transfer, u_dst_primaries, u_dst_transfer, u_sdr_white_nits, u_max_headroom);
    \\    float a_src = c.a;
    \\    if (is_split) {
    \\      vec4 ca = texture(u_tex0, uv_a);
    \\      a_src = (u_swizzle_rb != 0) ? ca.b : ca.r;
    \\    }
    \\    float a = clamp(a_src, 0.0, 1.0) * cov;
    \\    out_color = vec4(mapped * a, a);
    \\    return;
    \\  }
    \\  float y = 0.0;
    \\  float cb = 0.0;
    \\  float cr = 0.0;
    \\  float alpha_sample = 1.0;
    \\  if (u_mode == 3) {
    \\    float y10 = texture(u_tex0, uv_rgb).r * u_p010_scale;
    \\    vec2 uv10 = texture(u_tex1, uv_chroma).rg * u_p010_scale;
    \\    y = (u_full_range == 0) ? ((y10 - 64.0) / 876.0) : (y10 / 1023.0);
    \\    cb = (u_full_range == 0) ? ((uv10.x - 512.0) / 896.0) : ((uv10.x - 512.0) / 1023.0);
    \\    cr = (u_full_range == 0) ? ((uv10.y - 512.0) / 896.0) : ((uv10.y - 512.0) / 1023.0);
    \\    if (is_split) {
    \\      float a10 = texture(u_tex0, uv_a).r * u_p010_scale;
    \\      alpha_sample = clamp((u_full_range == 0) ? ((a10 - 64.0) / 876.0) : (a10 / 1023.0), 0.0, 1.0);
    \\    }
    \\  } else {
    \\    float y_raw = texture(u_tex0, uv_rgb).r;
    \\    vec2 uv_raw = texture(u_tex1, uv_chroma).rg;
    \\    y = (u_full_range == 0) ? (y_raw - (16.0 / 255.0)) * (255.0 / 219.0) : y_raw;
    \\    cb = (u_full_range == 0) ? (uv_raw.x - (128.0 / 255.0)) * (255.0 / 224.0) : (uv_raw.x - (128.0 / 255.0));
    \\    cr = (u_full_range == 0) ? (uv_raw.y - (128.0 / 255.0)) * (255.0 / 224.0) : (uv_raw.y - (128.0 / 255.0));
    \\    if (is_split) {
    \\      float a_raw = texture(u_tex0, uv_a).r;
    \\      alpha_sample = clamp((u_full_range == 0) ? (a_raw - (16.0 / 255.0)) * (255.0 / 219.0) : a_raw, 0.0, 1.0);
    \\    }
    \\  }
    \\  vec3 rgb = (u_color_matrix == 1)
    \\    ? vec3(y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb)
    \\    : ((u_color_matrix == 2)
    \\        ? vec3(y + 1.4746 * cr, y - 0.164553 * cb - 0.571353 * cr, y + 1.8814 * cb)
    \\        : vec3(y + 1.5748 * cr, y - 0.187324 * cb - 0.468124 * cr, y + 1.8556 * cb));
    \\  rgb = clamp(rgb, vec3(0.0), vec3(1.0));
    \\  vec3 mapped = zrMapVideoColor(rgb, u_src_primaries, u_src_transfer, u_dst_primaries, u_dst_transfer, u_sdr_white_nits, u_max_headroom);
    \\  float final_a = alpha_sample * cov;
    \\  out_color = vec4(mapped * final_a, final_a);
    \\}
;

const kQuadVertexEssl300: [:0]const u8 = "#version 300 es\nprecision highp float;\n" ++ kQuadVertexBody;
const kPlanarFragmentEssl300: [:0]const u8 = "#version 300 es\nprecision highp float;\n" ++ kPlanarFragmentBody;
const kQuadVertexGlsl330: [:0]const u8 = "#version 330 core\n" ++ kQuadVertexBody;
const kPlanarFragmentGlsl330: [:0]const u8 = "#version 330 core\n" ++ kPlanarFragmentBody;

const kExternalOesFragmentEssl300: [:0]const u8 =
    \\#version 300 es
    \\#extension GL_OES_EGL_image_external_essl3 : require
    \\precision highp float;
    \\in vec2 v_uv;
    \\out vec4 out_color;
    \\uniform vec2 u_viewport;
    \\uniform vec4 u_clip_rect;
    \\uniform vec4 u_radii;
    \\uniform int u_rotation;
    \\uniform int u_mirror_x;
    \\uniform int u_src_primaries;
    \\uniform int u_src_transfer;
    \\uniform int u_dst_primaries;
    \\uniform int u_dst_transfer;
    \\uniform float u_sdr_white_nits;
    \\uniform float u_max_headroom;
    \\uniform int u_alpha_layout;
    \\uniform vec4 u_rgb_rect;
    \\uniform vec4 u_alpha_rect;
    \\uniform vec2 u_tex_size;
    \\uniform samplerExternalOES u_ext_tex;
    \\
++ kColorMathGlsl ++
    \\
    \\float rrectSdf(vec2 p, vec4 clip_rect, vec4 radii) {
    \\  vec2 half_sz = clip_rect.zw * 0.5;
    \\  vec2 center = clip_rect.xy + half_sz;
    \\  vec2 q = p - center;
    \\  float r = (q.y < 0.0)
    \\              ? ((q.x < 0.0) ? radii.x : radii.y)
    \\              : ((q.x >= 0.0) ? radii.z : radii.w);
    \\  r = min(r, min(half_sz.x, half_sz.y));
    \\  vec2 d = abs(q) - half_sz + r;
    \\  return min(max(d.x, d.y), 0.0) + length(max(d, 0.0)) - r;
    \\}
    \\
    \\void main() {
    \\  vec2 frag_px = vec2(gl_FragCoord.x, u_viewport.y - gl_FragCoord.y);
    \\  float cov = clamp(0.5 - rrectSdf(frag_px, u_clip_rect, u_radii), 0.0, 1.0);
    \\  if (cov <= 0.0) {
    \\    out_color = vec4(0.0);
    \\    return;
    \\  }
    \\  vec2 u0 = v_uv;
    \\  if (u_mirror_x != 0) u0.x = 1.0 - u0.x;
    \\  vec2 uv = u0;
    \\  if (u_rotation == 90) uv = vec2(u0.y, 1.0 - u0.x);
    \\  else if (u_rotation == 180) uv = vec2(1.0 - u0.x, 1.0 - u0.y);
    \\  else if (u_rotation == 270) uv = vec2(1.0 - u0.y, u0.x);
    \\  bool is_split = (u_alpha_layout >= 1 && u_alpha_layout <= 4);
    \\  vec2 tsz = max(u_tex_size, vec2(1.0));
    \\  vec2 uv_rgb = uv;
    \\  vec2 uv_a = uv;
    \\  if (is_split) {
    \\    vec2 h0 = min(vec2(0.5) / tsz, u_rgb_rect.zw * 0.5);
    \\    vec2 ha = min(vec2(0.5) / tsz, u_alpha_rect.zw * 0.5);
    \\    uv_rgb = clamp(u_rgb_rect.xy + uv * u_rgb_rect.zw, u_rgb_rect.xy + h0, u_rgb_rect.xy + u_rgb_rect.zw - h0);
    \\    uv_a = clamp(u_alpha_rect.xy + uv * u_alpha_rect.zw, u_alpha_rect.xy + ha, u_alpha_rect.xy + u_alpha_rect.zw - ha);
    \\  }
    \\  vec4 c = texture(u_ext_tex, uv_rgb);
    \\  if (u_alpha_layout == 5) {
    \\    float a_in = clamp(c.a, 0.0, 1.0);
    \\    out_color = vec4(c.rgb * cov, a_in * cov);
    \\    return;
    \\  }
    \\  vec3 mapped = zrMapVideoColor(c.rgb, u_src_primaries, u_src_transfer, u_dst_primaries, u_dst_transfer, u_sdr_white_nits, u_max_headroom);
    \\  float a_src = is_split ? texture(u_ext_tex, uv_a).r : c.a;
    \\  float a = clamp(a_src, 0.0, 1.0) * cov;
    \\  out_color = vec4(mapped * a, a);
    \\}
;

const ProgramUniforms = struct {
    prog: u32 = 0,
    u_viewport: i32 = -1,
    u_dst_rect: i32 = -1,
    u_clip_rect: i32 = -1,
    u_radii: i32 = -1,
    u_mode: i32 = -1,
    u_color_matrix: i32 = -1,
    u_full_range: i32 = -1,
    u_rotation: i32 = -1,
    u_mirror_x: i32 = -1,
    u_swizzle_rb: i32 = -1,
    u_src_primaries: i32 = -1,
    u_src_transfer: i32 = -1,
    u_dst_primaries: i32 = -1,
    u_dst_transfer: i32 = -1,
    u_backing_linear: i32 = -1,
    u_sdr_white_nits: i32 = -1,
    u_max_headroom: i32 = -1,
    u_p010_scale: i32 = -1,
    u_alpha_layout: i32 = -1,
    u_rgb_rect: i32 = -1,
    u_alpha_rect: i32 = -1,
    u_tex_size: i32 = -1,
    u_tex0: i32 = -1,
    u_tex1: i32 = -1,
};

pub fn linkGlProgram(gl: GlProcs, vs_src: [:0]const u8, fs_src: [:0]const u8) ?u32 {
    const vs = gl.createShader(GlProcs.GL_VERTEX_SHADER);
    if (vs == 0) return null;
    defer gl.deleteShader(vs);
    const vs_arr = [_][*:0]const u8{vs_src.ptr};
    gl.shaderSource(vs, 1, &vs_arr, null);
    gl.compileShader(vs);
    var ok: i32 = 0;
    gl.getShaderiv(vs, GlProcs.GL_COMPILE_STATUS, &ok);
    if (ok == 0) return null;

    const fs = gl.createShader(GlProcs.GL_FRAGMENT_SHADER);
    if (fs == 0) return null;
    defer gl.deleteShader(fs);
    const fs_arr = [_][*:0]const u8{fs_src.ptr};
    gl.shaderSource(fs, 1, &fs_arr, null);
    gl.compileShader(fs);
    ok = 0;
    gl.getShaderiv(fs, GlProcs.GL_COMPILE_STATUS, &ok);
    if (ok == 0) return null;

    const prog = gl.createProgram();
    if (prog == 0) return null;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    ok = 0;
    gl.getProgramiv(prog, GlProcs.GL_LINK_STATUS, &ok);
    if (ok == 0) {
        gl.deleteProgram(prog);
        return null;
    }
    return prog;
}

fn compileProgram(gl: GlProcs, vs_src: [:0]const u8, fs_src: [:0]const u8) ?ProgramUniforms {
    const prog = linkGlProgram(gl, vs_src, fs_src) orelse return null;
    return .{
        .prog = prog,
        .u_viewport = gl.getUniformLocation(prog, "u_viewport"),
        .u_dst_rect = gl.getUniformLocation(prog, "u_dst_rect"),
        .u_clip_rect = gl.getUniformLocation(prog, "u_clip_rect"),
        .u_radii = gl.getUniformLocation(prog, "u_radii"),
        .u_mode = gl.getUniformLocation(prog, "u_mode"),
        .u_color_matrix = gl.getUniformLocation(prog, "u_color_matrix"),
        .u_full_range = gl.getUniformLocation(prog, "u_full_range"),
        .u_rotation = gl.getUniformLocation(prog, "u_rotation"),
        .u_mirror_x = gl.getUniformLocation(prog, "u_mirror_x"),
        .u_swizzle_rb = gl.getUniformLocation(prog, "u_swizzle_rb"),
        .u_src_primaries = gl.getUniformLocation(prog, "u_src_primaries"),
        .u_src_transfer = gl.getUniformLocation(prog, "u_src_transfer"),
        .u_dst_primaries = gl.getUniformLocation(prog, "u_dst_primaries"),
        .u_dst_transfer = gl.getUniformLocation(prog, "u_dst_transfer"),
        .u_backing_linear = gl.getUniformLocation(prog, "u_backing_linear"),
        .u_sdr_white_nits = gl.getUniformLocation(prog, "u_sdr_white_nits"),
        .u_max_headroom = gl.getUniformLocation(prog, "u_max_headroom"),
        .u_p010_scale = gl.getUniformLocation(prog, "u_p010_scale"),
        .u_alpha_layout = gl.getUniformLocation(prog, "u_alpha_layout"),
        .u_rgb_rect = gl.getUniformLocation(prog, "u_rgb_rect"),
        .u_alpha_rect = gl.getUniformLocation(prog, "u_alpha_rect"),
        .u_tex_size = gl.getUniformLocation(prog, "u_tex_size"),
        .u_tex0 = blk: {
            const loc = gl.getUniformLocation(prog, "u_tex0");
            break :blk if (loc >= 0) loc else gl.getUniformLocation(prog, "u_ext_tex");
        },
        .u_tex1 = gl.getUniformLocation(prog, "u_tex1"),
    };
}

pub const GlStateGuard = struct {
    prev_prog: i32 = 0,
    prev_vao: i32 = 0,
    prev_draw_fbo: i32 = 0,
    prev_read_fbo: i32 = 0,
    prev_active_tex: i32 = 0,
    prev_tex2d: [3]i32 = .{ 0, 0, 0 },
    prev_array_buf: i32 = 0,
    prev_unpack_buf: i32 = 0,
    prev_sampler: [3]i32 = .{ 0, 0, 0 },
    prev_color_mask: [4]i32 = .{ 1, 1, 1, 1 },
    prev_viewport: [4]i32 = .{ 0, 0, 0, 0 },
    prev_scissor_box: [4]i32 = .{ 0, 0, 0, 0 },
    prev_blend_src_rgb: i32 = @intCast(GlProcs.GL_ONE),
    prev_blend_dst_rgb: i32 = @intCast(GlProcs.GL_ZERO),
    prev_blend_src_a: i32 = @intCast(GlProcs.GL_ONE),
    prev_blend_dst_a: i32 = @intCast(GlProcs.GL_ZERO),
    blend_was_on: bool = false,
    scissor_was_on: bool = false,
    depth_was_on: bool = false,
    stencil_was_on: bool = false,
    cull_was_on: bool = false,

    pub fn capture(gl: GlProcs) GlStateGuard {
        var g: GlStateGuard = .{};
        gl.getIntegerv(GlProcs.GL_CURRENT_PROGRAM, @ptrCast(&g.prev_prog));
        if (gl.bindVertexArray != null) {
            gl.getIntegerv(GlProcs.GL_VERTEX_ARRAY_BINDING, @ptrCast(&g.prev_vao));
        }
        gl.getIntegerv(GlProcs.GL_DRAW_FRAMEBUFFER_BINDING, @ptrCast(&g.prev_draw_fbo));
        gl.getIntegerv(GlProcs.GL_READ_FRAMEBUFFER_BINDING, @ptrCast(&g.prev_read_fbo));
        gl.getIntegerv(GlProcs.GL_ACTIVE_TEXTURE, @ptrCast(&g.prev_active_tex));
        inline for (0..3) |u| {
            gl.activeTexture(GlProcs.GL_TEXTURE0 + @as(u32, @intCast(u)));
            gl.getIntegerv(GlProcs.GL_TEXTURE_BINDING_2D, @ptrCast(&g.prev_tex2d[u]));
            if (gl.bindSampler) |bs| {
                gl.getIntegerv(GlProcs.GL_SAMPLER_BINDING, @ptrCast(&g.prev_sampler[u]));
                bs(@intCast(u), 0);
            }
        }
        if (g.prev_active_tex != 0) {
            gl.activeTexture(@intCast(g.prev_active_tex));
        }
        gl.getIntegerv(GlProcs.GL_COLOR_WRITEMASK, &g.prev_color_mask);
        if (gl.bindBuffer) |bb| {
            gl.getIntegerv(GlProcs.GL_ARRAY_BUFFER_BINDING, @ptrCast(&g.prev_array_buf));
            gl.getIntegerv(GlProcs.GL_PIXEL_UNPACK_BUFFER_BINDING, @ptrCast(&g.prev_unpack_buf));
            bb(GlProcs.GL_PIXEL_UNPACK_BUFFER, 0);
        }
        gl.getIntegerv(GlProcs.GL_VIEWPORT, &g.prev_viewport);
        gl.getIntegerv(GlProcs.GL_SCISSOR_BOX, &g.prev_scissor_box);
        gl.getIntegerv(GlProcs.GL_BLEND_SRC_RGB, @ptrCast(&g.prev_blend_src_rgb));
        gl.getIntegerv(GlProcs.GL_BLEND_DST_RGB, @ptrCast(&g.prev_blend_dst_rgb));
        gl.getIntegerv(GlProcs.GL_BLEND_SRC_ALPHA, @ptrCast(&g.prev_blend_src_a));
        gl.getIntegerv(GlProcs.GL_BLEND_DST_ALPHA, @ptrCast(&g.prev_blend_dst_a));
        g.blend_was_on = gl.isEnabled(GlProcs.GL_BLEND) != 0;
        g.scissor_was_on = gl.isEnabled(GlProcs.GL_SCISSOR_TEST) != 0;
        g.depth_was_on = gl.isEnabled(GlProcs.GL_DEPTH_TEST) != 0;
        g.stencil_was_on = gl.isEnabled(GlProcs.GL_STENCIL_TEST) != 0;
        g.cull_was_on = gl.isEnabled(GlProcs.GL_CULL_FACE) != 0;
        return g;
    }

    pub fn restore(self: GlStateGuard, gl: GlProcs) void {
        if (self.blend_was_on) gl.enable(GlProcs.GL_BLEND) else gl.disable(GlProcs.GL_BLEND);
        if (self.scissor_was_on) gl.enable(GlProcs.GL_SCISSOR_TEST) else gl.disable(GlProcs.GL_SCISSOR_TEST);
        if (self.depth_was_on) gl.enable(GlProcs.GL_DEPTH_TEST) else gl.disable(GlProcs.GL_DEPTH_TEST);
        if (self.stencil_was_on) gl.enable(GlProcs.GL_STENCIL_TEST) else gl.disable(GlProcs.GL_STENCIL_TEST);
        if (self.cull_was_on) gl.enable(GlProcs.GL_CULL_FACE) else gl.disable(GlProcs.GL_CULL_FACE);

        if (self.prev_blend_src_rgb > 0 and self.prev_blend_src_a > 0) {
            gl.blendFuncSeparate(
                @intCast(self.prev_blend_src_rgb),
                @intCast(self.prev_blend_dst_rgb),
                @intCast(self.prev_blend_src_a),
                @intCast(self.prev_blend_dst_a),
            );
        }

        gl.colorMask(
            if (self.prev_color_mask[0] != 0) 1 else 0,
            if (self.prev_color_mask[1] != 0) 1 else 0,
            if (self.prev_color_mask[2] != 0) 1 else 0,
            if (self.prev_color_mask[3] != 0) 1 else 0,
        );
        if (gl.bindBuffer) |bb| {
            bb(GlProcs.GL_ARRAY_BUFFER, @intCast(self.prev_array_buf));
            bb(GlProcs.GL_PIXEL_UNPACK_BUFFER, @intCast(self.prev_unpack_buf));
        }
        inline for (0..3) |u| {
            if (gl.bindSampler) |bs| {
                bs(@intCast(u), @intCast(self.prev_sampler[u]));
            }
            gl.activeTexture(GlProcs.GL_TEXTURE0 + @as(u32, @intCast(u)));
            gl.bindTexture(GlProcs.GL_TEXTURE_2D, @intCast(self.prev_tex2d[u]));
        }
        if (self.prev_active_tex != 0) {
            gl.activeTexture(@intCast(self.prev_active_tex));
        }

        if (gl.bindVertexArray) |bva| bva(@intCast(self.prev_vao));
        gl.useProgram(@intCast(self.prev_prog));
        gl.bindFramebuffer(GlProcs.GL_DRAW_FRAMEBUFFER, @intCast(self.prev_draw_fbo));
        gl.bindFramebuffer(GlProcs.GL_READ_FRAMEBUFFER, @intCast(self.prev_read_fbo));
        gl.viewport(self.prev_viewport[0], self.prev_viewport[1], self.prev_viewport[2], self.prev_viewport[3]);
        gl.scissor(self.prev_scissor_box[0], self.prev_scissor_box[1], self.prev_scissor_box[2], self.prev_scissor_box[3]);
    }
};

const ScopedEmptyVao = struct {
    gl: GlProcs,
    temp_vao: u32 = 0,

    fn bind(gl: GlProcs, provided_vao: u32) ScopedEmptyVao {
        var scope: ScopedEmptyVao = .{ .gl = gl };
        if (provided_vao != 0) {
            if (gl.bindVertexArray) |bva| bva(provided_vao);
        } else if (gl.isGlesContext()) {
            // GLES 3.0 allows attributeless gl_VertexID draws with the default VAO 0.
            if (gl.bindVertexArray) |bva| bva(0);
        } else if (gl.genVertexArrays) |gva| {
            if (gl.bindVertexArray) |bva| {
                gva(1, &scope.temp_vao);
                bva(scope.temp_vao);
            }
        }
        return scope;
    }

    fn deinit(self: *ScopedEmptyVao) void {
        if (self.temp_vao != 0) {
            if (self.gl.bindVertexArray) |bva| bva(0);
            if (self.gl.deleteVertexArrays) |dva| dva(1, &self.temp_vao);
            self.temp_vao = 0;
        }
    }
};

pub const GlesVideoCompositor = struct {
    planar: ?ProgramUniforms = null,
    external_oes: ?ProgramUniforms = null,
    oes_checked: bool = false,
    linear_comp_tex: u32 = 0,
    linear_comp_w: i32 = 0,
    linear_comp_h: i32 = 0,
    ext_cache: ext.ImportCache(GlesImport) = .{},
    cache_egl: ?EglProcs = null,
    cache_dpy: ?*anyopaque = null,

    /// One imported hardware frame: an `EGLImage` (plus optional second plane) bound to GL
    /// textures, optionally holding an opened ANGLE D3D11 shared texture for keyed mutex use.
    const GlesImport = struct {
        img0: ?*anyopaque = null,
        img1: ?*anyopaque = null,
        tex0: u32 = 0,
        tex1: u32 = 0,
        opened: ?win_d3d11.OpenedDxgiTexture = null,
    };

    fn releaseGlesImport(gl: GlProcs, egl: EglProcs, dpy: *anyopaque, imp: GlesImport) void {
        if (imp.tex0 != 0) gl.deleteTextures(1, &imp.tex0);
        if (imp.tex1 != 0) gl.deleteTextures(1, &imp.tex1);
        if (comptime builtin.target.os.tag == .windows) {
            if (imp.opened) |o| o.close();
        }
        if (egl.destroyImageKHR) |destroy_img| {
            if (imp.img1) |i| _ = destroy_img(dpy, i);
            if (imp.img0) |i| _ = destroy_img(dpy, i);
        }
    }

    fn releaseGlesEvicted(gl: GlProcs, egl: EglProcs, dpy: *anyopaque, evicted: *ext.ImportCache(GlesImport).Evicted) void {
        for (evicted.slice()) |imp| releaseGlesImport(gl, egl, dpy, imp);
        evicted.len = 0;
    }

    fn extDesc(frame: ext.ExternalFrame, filter: i32) ext.ImportDesc {
        const fmt: ext.BufferFormat = switch (frame.buffer) {
            .iosurface => |b| b.format,
            .dxgi_shared => |b| b.format,
            .dmabuf => |b| b.format,
            .ahardware_buffer => |b| b.format,
            .cpu => |b| b.format,
        };
        return .{ .width = frame.width, .height = frame.height, .format = fmt, .tag = @intCast(filter) };
    }

    /// Rule B lookup for one streamed frame: a cache hit yields the handle, a cacheable miss
    /// yields the key to insert under, and `null` key + `null` hit means uncacheable.
    const ExtLookup = struct { key: ?ext.ImportKey = null, hit: ?GlesImport = null };

    fn beginExtFrame(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        egl: EglProcs,
        dpy: *anyopaque,
        reg: ?*ext.ExternalTextureRegistry,
        stream: ext.ExternalStreamId,
        frame: ext.ExternalFrame,
        filter: i32,
    ) ExtLookup {
        var out = ExtLookup{};
        const r = reg orelse return out;
        var evicted: ext.ImportCache(GlesImport).Evicted = .{};
        out.key = self.ext_cache.beginFrame(stream, frame, 0, &evicted);
        releaseGlesEvicted(gl, egl, dpy, &evicted);
        const k = out.key orelse return out;
        if (self.ext_cache.lookup(k, extDesc(frame, filter), ext.nowNs(r))) |e| {
            out.hit = e.handle;
            out.key = null;
        }
        return out;
    }

    fn insertExt(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        egl: EglProcs,
        dpy: *anyopaque,
        reg: ?*ext.ExternalTextureRegistry,
        key: ?ext.ImportKey,
        desc: ext.ImportDesc,
        imp: GlesImport,
    ) bool {
        const r = reg orelse return false;
        const k = key orelse return false;
        self.cache_egl = egl;
        self.cache_dpy = dpy;
        var evicted: ext.ImportCache(GlesImport).Evicted = .{};
        self.ext_cache.insert(.{ .key = k, .desc = desc, .last_hit_ns = ext.nowNs(r), .handle = imp }, &evicted);
        releaseGlesEvicted(gl, egl, dpy, &evicted);
        return true;
    }

    /// Server-side wait on the producer's `sync_file`; `eglCreateSyncKHR` owns the `dup`'d fd.
    fn waitDmabufFence(gl: GlProcs, egl: EglProcs, dpy: *anyopaque, fence_fd: i32) void {
        const create_sync = egl.createSyncKHR orelse return;
        const wait_sync = egl.waitSyncKHR orelse return;
        const destroy_sync = egl.destroySyncKHR orelse return;
        if (!egl.hasExtension(dpy, "EGL_ANDROID_native_fence_sync") or !egl.hasExtension(dpy, "EGL_KHR_wait_sync")) return;
        const dup_fd = ext.dupBorrowedFd(fence_fd) orelse return;
        var attrs = [_]i32{ EglProcs.EGL_SYNC_NATIVE_FENCE_FD_ANDROID, dup_fd, EglProcs.EGL_NONE };
        const sync = create_sync(dpy, EglProcs.EGL_SYNC_NATIVE_FENCE_ANDROID, &attrs) orelse {
            ext.closeFd(dup_fd);
            return;
        };
        _ = wait_sync(dpy, sync, 0);
        gl.flush();
        _ = destroy_sync(dpy, sync);
    }

    fn sweepExtCache(self: *GlesVideoCompositor, gl: GlProcs, egl: EglProcs, dpy: ?*anyopaque, reg: *ext.ExternalTextureRegistry) void {
        const display = dpy orelse (if (egl.getCurrentDisplay) |gcd| gcd() else null) orelse return;
        var evicted: ext.ImportCache(GlesImport).Evicted = .{};
        self.ext_cache.sweep(reg, 0, ext.nowNs(reg), &evicted);
        releaseGlesEvicted(gl, egl, display, &evicted);
    }

    pub fn destroy(self: *GlesVideoCompositor, gl_opt: ?GlProcs) void {
        if (gl_opt) |gl| {
            if (self.planar) |p| gl.deleteProgram(p.prog);
            if (self.external_oes) |p| gl.deleteProgram(p.prog);
            if (self.linear_comp_tex != 0) gl.deleteTextures(1, &self.linear_comp_tex);
            if (self.cache_egl != null and self.cache_dpy != null) {
                var evicted: ext.ImportCache(GlesImport).Evicted = .{};
                self.ext_cache.dropAll(&evicted);
                releaseGlesEvicted(gl, self.cache_egl.?, self.cache_dpy.?, &evicted);
            }
        }
        self.* = .{};
    }

    fn ensureLinearCompTex(self: *GlesVideoCompositor, gl: GlProcs, w: i32, h: i32) bool {
        if (w <= 0 or h <= 0) return false;
        if (self.linear_comp_tex != 0 and self.linear_comp_w == w and self.linear_comp_h == h) {
            return true;
        }
        if (self.linear_comp_tex != 0) {
            gl.deleteTextures(1, &self.linear_comp_tex);
            self.linear_comp_tex = 0;
        }
        gl.genTextures(1, &self.linear_comp_tex);
        if (self.linear_comp_tex == 0) return false;
        gl.activeTexture(GlProcs.GL_TEXTURE0);
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, self.linear_comp_tex);
        setupTex2DParams(gl, GlProcs.GL_LINEAR);
        gl.texImage2D(
            GlProcs.GL_TEXTURE_2D,
            0,
            @intCast(GlProcs.GL_RGBA16F),
            w,
            h,
            0,
            GlProcs.GL_RGBA,
            GlProcs.GL_HALF_FLOAT,
            null,
        );
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, 0);
        self.linear_comp_w = w;
        self.linear_comp_h = h;
        return true;
    }

    fn ensureReady(self: *GlesVideoCompositor, gl: GlProcs) bool {
        if (self.planar == null) {
            self.planar = if (gl.isGlesContext())
                (compileProgram(gl, kQuadVertexEssl300, kPlanarFragmentEssl300) orelse
                    compileProgram(gl, kQuadVertexGlsl330, kPlanarFragmentGlsl330))
            else
                (compileProgram(gl, kQuadVertexGlsl330, kPlanarFragmentGlsl330) orelse
                    compileProgram(gl, kQuadVertexEssl300, kPlanarFragmentEssl300));
            if (self.planar == null) return false;
        }
        return true;
    }

    fn ensureExternalOes(self: *GlesVideoCompositor, gl: GlProcs) ?ProgramUniforms {
        if (!self.oes_checked) {
            self.oes_checked = true;
            if (gl.hasExtension("GL_OES_EGL_image_external_essl3")) {
                self.external_oes = compileProgram(gl, kQuadVertexEssl300, kExternalOesFragmentEssl300);
            }
        }
        return self.external_oes;
    }

    fn setupBackingOverlay(
        gl: GlProcs,
        p: ProgramUniforms,
        tex_id: u32,
        fw: f32,
        fh: f32,
        backing_is_linear: bool,
        pipeline: geom.ColorPipeline,
    ) void {
        gl.useProgram(p.prog);
        gl.uniform2f(p.u_viewport, fw, fh);
        gl.uniform4f(p.u_dst_rect, 0, 0, fw, fh);
        gl.uniform1i(p.u_mode, 2);
        if (p.u_backing_linear >= 0) gl.uniform1i(p.u_backing_linear, if (backing_is_linear) 1 else 0);
        if (p.u_dst_primaries >= 0) gl.uniform1i(p.u_dst_primaries, @intCast(@backingInt(pipeline.primaries)));
        if (p.u_dst_transfer >= 0) gl.uniform1i(p.u_dst_transfer, @intCast(@backingInt(pipeline.transfer)));
        if (gl.uniform1f) |u1f| {
            if (p.u_sdr_white_nits >= 0) u1f(p.u_sdr_white_nits, pipeline.effectiveSdrWhiteNits());
            if (p.u_max_headroom >= 0) u1f(p.u_max_headroom, pipeline.effectiveHeadroom());
        }
        gl.uniform1i(p.u_tex0, 0);
        if (p.u_tex1 >= 0) gl.uniform1i(p.u_tex1, 0);
        gl.activeTexture(GlProcs.GL_TEXTURE0);
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, tex_id);
    }

    fn drawBackingOverlay(
        gl: GlProcs,
        p: ProgramUniforms,
        tex_id: u32,
        fw: f32,
        fh: f32,
        backing_is_linear: bool,
        pipeline: geom.ColorPipeline,
    ) void {
        setupBackingOverlay(gl, p, tex_id, fw, fh, backing_is_linear, pipeline);
        gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);
    }

    /// Copy persistent 1x UI `backing_gl_tex` directly onto `target_fbo`.
    pub fn presentBackingOnly(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        backing_gl_tex: u32,
        target_fbo: u32,
        full_w: i32,
        full_h: i32,
    ) bool {
        return self.presentBackingOnlyWithPipeline(gl, backing_gl_tex, false, .{}, target_fbo, full_w, full_h);
    }

    pub fn presentBackingOnlyWithPipeline(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        backing_gl_tex: u32,
        backing_is_linear: bool,
        pipeline: geom.ColorPipeline,
        target_fbo: u32,
        full_w: i32,
        full_h: i32,
    ) bool {
        return self.presentBackingOnlyWithPipelineVao(gl, backing_gl_tex, backing_is_linear, pipeline, target_fbo, full_w, full_h, 0);
    }

    pub fn presentBackingOnlyWithPipelineVao(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        backing_gl_tex: u32,
        backing_is_linear: bool,
        pipeline: geom.ColorPipeline,
        target_fbo: u32,
        full_w: i32,
        full_h: i32,
        empty_vao: u32,
    ) bool {
        return self.presentBackingOnlyWithDamageVao(
            gl,
            backing_gl_tex,
            backing_is_linear,
            pipeline,
            target_fbo,
            full_w,
            full_h,
            empty_vao,
            &.{},
        );
    }

    pub fn presentBackingOnlyWithDamageVao(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        backing_gl_tex: u32,
        backing_is_linear: bool,
        pipeline: geom.ColorPipeline,
        target_fbo: u32,
        full_w: i32,
        full_h: i32,
        empty_vao: u32,
        damage_rects: []const [4]i32,
    ) bool {
        if (backing_gl_tex == 0 or full_w <= 0 or full_h <= 0) return false;
        if (!self.ensureReady(gl)) return false;

        const guard = GlStateGuard.capture(gl);
        defer guard.restore(gl);

        var empty_vao_scope = ScopedEmptyVao.bind(gl, empty_vao);
        defer empty_vao_scope.deinit();

        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, target_fbo);
        gl.viewport(0, 0, full_w, full_h);
        gl.colorMask(1, 1, 1, 1);
        gl.disable(GlProcs.GL_SCISSOR_TEST);
        gl.disable(GlProcs.GL_DEPTH_TEST);
        gl.disable(GlProcs.GL_STENCIL_TEST);
        gl.disable(GlProcs.GL_CULL_FACE);
        gl.disable(GlProcs.GL_BLEND);

        setupBackingOverlay(
            gl,
            self.planar.?,
            backing_gl_tex,
            @floatFromInt(full_w),
            @floatFromInt(full_h),
            backing_is_linear,
            pipeline,
        );
        if (damage_rects.len == 0) {
            gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);
            return true;
        }
        gl.enable(GlProcs.GL_SCISSOR_TEST);
        for (damage_rects) |r| {
            const bl = compositor.SwapchainDamageRing.toEglBottomLeftRect(r, full_h);
            if (bl[2] <= 0 or bl[3] <= 0) continue;
            gl.scissor(bl[0], bl[1], bl[2], bl[3]);
            gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);
        }
        return true;
    }

    /// Composite all external underlay quads + persistent 1x UI `backing_gl_tex` onto `target_fbo`.
    pub fn compositePresent(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        egl: EglProcs,
        egl_display: ?*anyopaque,
        reg: *ext.ExternalTextureRegistry,
        window_id: u32,
        present_seq: u64,
        slots: []const compositor.PlannedExternalSlot,
        paint_scale: f32,
        backing_gl_tex: u32,
        target_fbo: u32,
        full_w: i32,
        full_h: i32,
    ) bool {
        return self.compositePresentWithPipeline(
            gl,
            egl,
            egl_display,
            reg,
            window_id,
            present_seq,
            slots,
            paint_scale,
            .{},
            backing_gl_tex,
            false,
            target_fbo,
            full_w,
            full_h,
        );
    }

    pub fn compositePresentWithPipeline(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        egl: EglProcs,
        egl_display: ?*anyopaque,
        reg: *ext.ExternalTextureRegistry,
        window_id: u32,
        present_seq: u64,
        slots: []const compositor.PlannedExternalSlot,
        paint_scale: f32,
        pipeline: geom.ColorPipeline,
        backing_gl_tex: u32,
        backing_is_linear: bool,
        target_fbo: u32,
        full_w: i32,
        full_h: i32,
    ) bool {
        return self.compositePresentWithPipelineVao(
            gl,
            egl,
            egl_display,
            reg,
            window_id,
            present_seq,
            slots,
            paint_scale,
            pipeline,
            backing_gl_tex,
            backing_is_linear,
            target_fbo,
            full_w,
            full_h,
            0,
        );
    }

    pub fn compositePresentWithPipelineVao(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        egl: EglProcs,
        egl_display: ?*anyopaque,
        reg: *ext.ExternalTextureRegistry,
        window_id: u32,
        present_seq: u64,
        slots: []const compositor.PlannedExternalSlot,
        paint_scale: f32,
        pipeline: geom.ColorPipeline,
        backing_gl_tex: u32,
        backing_is_linear: bool,
        target_fbo: u32,
        full_w: i32,
        full_h: i32,
        empty_vao: u32,
    ) bool {
        if (backing_gl_tex == 0 or full_w <= 0 or full_h <= 0) return false;
        if (!self.ensureReady(gl)) return false;

        const guard = GlStateGuard.capture(gl);
        defer guard.restore(gl);

        var empty_vao_scope = ScopedEmptyVao.bind(gl, empty_vao);
        defer empty_vao_scope.deinit();

        var linear_fbo: u32 = 0;
        defer if (linear_fbo != 0) gl.deleteFramebuffers(1, &linear_fbo);

        var use_linear_comp = false;
        if (backing_is_linear and pipeline.transfer != .linear and self.ensureLinearCompTex(gl, full_w, full_h)) {
            gl.genFramebuffers(1, &linear_fbo);
            if (linear_fbo != 0) {
                gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, linear_fbo);
                gl.framebufferTexture2D(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_COLOR_ATTACHMENT0, GlProcs.GL_TEXTURE_2D, self.linear_comp_tex, 0);
                if (gl.checkFramebufferStatus(GlProcs.GL_FRAMEBUFFER) == GlProcs.GL_FRAMEBUFFER_COMPLETE) {
                    use_linear_comp = true;
                } else {
                    gl.deleteFramebuffers(1, &linear_fbo);
                    linear_fbo = 0;
                }
            }
        }

        const comp_fbo: u32 = if (use_linear_comp) linear_fbo else target_fbo;
        var quad_pipeline = pipeline;
        if (use_linear_comp) {
            quad_pipeline.transfer = .linear;
        }

        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, comp_fbo);
        gl.viewport(0, 0, full_w, full_h);
        gl.colorMask(1, 1, 1, 1);
        gl.disable(GlProcs.GL_SCISSOR_TEST);
        gl.disable(GlProcs.GL_DEPTH_TEST);
        gl.disable(GlProcs.GL_STENCIL_TEST);
        gl.disable(GlProcs.GL_CULL_FACE);
        gl.enable(GlProcs.GL_BLEND);
        gl.blendEquation(GlProcs.GL_FUNC_ADD);
        gl.blendFuncSeparate(GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA);

        gl.clearColor(0, 0, 0, 0);
        gl.clear(GlProcs.GL_COLOR_BUFFER_BIT);

        const fw: f32 = @floatFromInt(full_w);
        const fh: f32 = @floatFromInt(full_h);

        for (slots) |slot| {
            if (!slot.hasUnderlayQuads()) continue;
            const acq = reg.acquireForPresent(slot.cmd.stream, window_id, present_seq) orelse continue;
            for (slot.underlayClips()) |clip_rr| {
                self.drawExternalQuadClip(gl, egl, egl_display, acq.frame, slot, clip_rr, quad_pipeline, paint_scale, fw, fh, reg);
            }
        }

        gl.blendEquation(GlProcs.GL_FUNC_ADD);
        gl.blendFuncSeparate(GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA);
        drawBackingOverlay(gl, self.planar.?, backing_gl_tex, fw, fh, backing_is_linear, quad_pipeline);

        for (slots) |slot| {
            if (slot.mode != .present_overlay) continue;
            const acq = reg.acquireForPresent(slot.cmd.stream, window_id, present_seq) orelse continue;
            switch (slot.cmd.blend_mode) {
                .plus => gl.blendFuncSeparate(GlProcs.GL_ONE, GlProcs.GL_ONE, GlProcs.GL_ONE, GlProcs.GL_ONE),
                .screen => gl.blendFuncSeparate(GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_COLOR, GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA),
                else => gl.blendFuncSeparate(GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA),
            }
            self.drawExternalQuadClip(gl, egl, egl_display, acq.frame, slot, slot.clip_rrect, quad_pipeline, paint_scale, fw, fh, reg);
        }

        if (use_linear_comp) {
            gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, target_fbo);
            gl.viewport(0, 0, full_w, full_h);
            gl.disable(GlProcs.GL_BLEND);
            drawBackingOverlay(gl, self.planar.?, self.linear_comp_tex, fw, fh, true, pipeline);
        }

        self.sweepExtCache(gl, egl, egl_display, reg);
        return true;
    }

    pub fn stageExternalToRgba(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        egl: EglProcs,
        egl_display: ?*anyopaque,
        frame: ext.ExternalFrame,
        dst_rgba: []u8,
    ) bool {
        return self.stageExternalSubRect(
            gl,
            egl,
            egl_display,
            frame,
            .{ .x = 0, .y = 0, .w = frame.width, .h = frame.height },
            .{},
            false,
            dst_rgba,
        );
    }

    pub fn stageExternalSubRect(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        egl: EglProcs,
        egl_display: ?*anyopaque,
        frame: ext.ExternalFrame,
        sub: color_conv.SubRect,
        pipeline: geom.ColorPipeline,
        want_f16: bool,
        dst_bytes: []u8,
    ) bool {
        const read_px = gl.readPixels orelse return false;
        if (frame.width == 0 or frame.height == 0 or sub.w == 0 or sub.h == 0) return false;
        if (sub.x + sub.w > frame.width or sub.y + sub.h > frame.height) return false;
        const bpp: usize = if (want_f16) 8 else 4;
        const row_bytes = std.math.mul(usize, sub.w, bpp) catch return false;
        const need = std.math.mul(usize, row_bytes, sub.h) catch return false;
        if (dst_bytes.len < need) return false;
        if (!self.ensureReady(gl)) return false;

        const guard = GlStateGuard.capture(gl);
        defer guard.restore(gl);

        var tex: u32 = 0;
        var fbo: u32 = 0;
        gl.genTextures(1, &tex);
        if (tex == 0) return false;
        defer gl.deleteTextures(1, &tex);

        const internal_fmt: i32 = if (want_f16) @intCast(GlProcs.GL_RGBA16F) else @intCast(GlProcs.GL_RGBA8);
        const pixel_type: u32 = if (want_f16) GlProcs.GL_HALF_FLOAT else GlProcs.GL_UNSIGNED_BYTE;

        gl.activeTexture(GlProcs.GL_TEXTURE0);
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, tex);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_NEAREST);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_NEAREST);
        gl.texImage2D(
            GlProcs.GL_TEXTURE_2D,
            0,
            internal_fmt,
            @intCast(sub.w),
            @intCast(sub.h),
            0,
            GlProcs.GL_RGBA,
            pixel_type,
            null,
        );

        gl.genFramebuffers(1, &fbo);
        if (fbo == 0) return false;
        defer gl.deleteFramebuffers(1, &fbo);

        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_COLOR_ATTACHMENT0, GlProcs.GL_TEXTURE_2D, tex, 0);
        if (gl.checkFramebufferStatus(GlProcs.GL_FRAMEBUFFER) != GlProcs.GL_FRAMEBUFFER_COMPLETE) return false;

        gl.viewport(0, 0, @intCast(sub.w), @intCast(sub.h));
        gl.disable(GlProcs.GL_SCISSOR_TEST);
        gl.disable(GlProcs.GL_DEPTH_TEST);
        gl.disable(GlProcs.GL_STENCIL_TEST);
        gl.disable(GlProcs.GL_CULL_FACE);
        gl.disable(GlProcs.GL_BLEND);
        gl.colorMask(1, 1, 1, 1);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(GlProcs.GL_COLOR_BUFFER_BIT);
        var empty_vao_scope = ScopedEmptyVao.bind(gl, 0);
        defer empty_vao_scope.deinit();
        if (gl.bindSampler) |bs| {
            bs(0, 0);
            bs(1, 0);
        }

        const fw: f32 = @floatFromInt(frame.width);
        const fh: f32 = @floatFromInt(frame.height);
        const sub_wf: f32 = @floatFromInt(sub.w);
        const sub_hf: f32 = @floatFromInt(sub.h);
        const shifted_world = geom.Rect{
            .x = -@as(f32, @floatFromInt(sub.x)),
            .y = -@as(f32, @floatFromInt(sub.y)),
            .w = fw,
            .h = fh,
        };
        const sub_clip = geom.RRect{ .rect = .{ .x = 0, .y = 0, .w = sub_wf, .h = sub_hf } };
        const fake_slot = compositor.PlannedExternalSlot{
            .layer_id = 0,
            .cmd = .{ .stream = .invalid, .dst = shifted_world, .sampling = .nearest },
            .world_rect = shifted_world,
            .clip_rrect = sub_clip,
            .opacity = 1.0,
            .mode = .present_underlay,
        };
        var stage_pipe = pipeline;
        if (want_f16) stage_pipe.transfer = .linear;
        self.drawExternalQuadClip(gl, egl, egl_display, frame, fake_slot, sub_clip, stage_pipe, 1.0, sub_wf, sub_hf, null);

        gl.pixelStorei(GlProcs.GL_PACK_ALIGNMENT, 1);
        read_px(0, 0, @intCast(sub.w), @intCast(sub.h), GlProcs.GL_RGBA, pixel_type, dst_bytes.ptr);

        var y_top: usize = 0;
        var y_bot: usize = @as(usize, sub.h) - 1;
        while (y_top < y_bot) : ({
            y_top += 1;
            y_bot -= 1;
        }) {
            const top_row = dst_bytes[y_top * row_bytes ..][0..row_bytes];
            const bot_row = dst_bytes[y_bot * row_bytes ..][0..row_bytes];
            for (top_row, bot_row) |*a, *b| {
                const tmp = a.*;
                a.* = b.*;
                b.* = tmp;
            }
        }
        return true;
    }

    fn setAlphaUniforms(gl: GlProcs, p: ProgramUniforms, slot: compositor.PlannedExternalSlot, frame: ext.ExternalFrame) void {
        const is_overlay = slot.mode == .present_overlay and slot.cmd.alpha_layout != .none;
        const layout_i: i32 = if (is_overlay) @intCast(@backingInt(slot.cmd.alpha_layout)) else 0;
        const rects: geom.ExternalAlphaLayout.ResolvedRects = if (is_overlay)
            slot.cmd.alpha_layout.resolveRects(slot.cmd.rgb_rect_norm, slot.cmd.alpha_rect_norm)
        else
            .{ .rgb = .{ .x = 0, .y = 0, .w = 1, .h = 1 }, .alpha = .{ .x = 0, .y = 0, .w = 1, .h = 1 } };
        if (p.u_alpha_layout >= 0) gl.uniform1i(p.u_alpha_layout, layout_i);
        if (p.u_rgb_rect >= 0) gl.uniform4f(p.u_rgb_rect, rects.rgb.x, rects.rgb.y, rects.rgb.w, rects.rgb.h);
        if (p.u_alpha_rect >= 0) gl.uniform4f(p.u_alpha_rect, rects.alpha.x, rects.alpha.y, rects.alpha.w, rects.alpha.h);
        if (p.u_tex_size >= 0) gl.uniform2f(p.u_tex_size, @floatFromInt(@max(frame.width, 1)), @floatFromInt(@max(frame.height, 1)));
    }

    fn drawExternalQuadClip(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        egl: EglProcs,
        egl_display: ?*anyopaque,
        frame: ext.ExternalFrame,
        slot: compositor.PlannedExternalSlot,
        clip_rr: geom.RRect,
        pipeline: geom.ColorPipeline,
        scale: f32,
        fw: f32,
        fh: f32,
        reg: ?*ext.ExternalTextureRegistry,
    ) void {
        const filter: i32 = if (slot.cmd.sampling == .nearest) GlProcs.GL_NEAREST else GlProcs.GL_LINEAR;
        const dst_x = slot.world_rect.x * scale;
        const dst_y = slot.world_rect.y * scale;
        const dst_w = slot.world_rect.w * scale;
        const dst_h = slot.world_rect.h * scale;
        const clip_x = clip_rr.rect.x * scale;
        const clip_y = clip_rr.rect.y * scale;
        const clip_w = clip_rr.rect.w * scale;
        const clip_h = clip_rr.rect.h * scale;
        const r_tl = clip_rr.radii.top_left * scale;
        const r_tr = clip_rr.radii.top_right * scale;
        const r_br = clip_rr.radii.bottom_right * scale;
        const r_bl = clip_rr.radii.bottom_left * scale;
        const rot: i32 = @intCast(@backingInt(slot.cmd.rotation));
        const mir: i32 = if (slot.cmd.mirror_x) 1 else 0;
        const cm: i32 = @intCast(@backingInt(frame.color_space.matrix));
        const fr: i32 = if (frame.color_space.range == .full) 1 else 0;

        switch (frame.buffer) {
            .dmabuf => |dma| {
                const oes_prog = self.ensureExternalOes(gl) orelse return;
                const dpy = egl_display orelse (if (egl.getCurrentDisplay) |gcd| gcd() else null) orelse return;
                const create_img = egl.createImageKHR orelse return;
                const img_target = gl.eglImageTargetTexture2DOES orelse return;
                if (dma.plane_count == 0 or dma.plane_count > 4) return;

                const lookup = self.beginExtFrame(gl, egl, dpy, reg, slot.cmd.stream, frame, filter);
                var imp: GlesImport = lookup.hit orelse .{};
                var cached = lookup.hit != null;
                if (!cached) {
                    const has_mod = dma.modifier != EglProcs.DRM_FORMAT_MOD_INVALID and
                        egl.hasExtension(dpy, "EGL_EXT_image_dma_buf_import_modifiers");
                    var attrs: [dmabuf_egl_attrs_len]i32 = undefined;
                    _ = buildDmabufEglAttrs(frame.width, frame.height, dma, frame.color_space, has_mod, &attrs);

                    imp.img0 = create_img(dpy, EglProcs.EGL_NO_CONTEXT, EglProcs.EGL_LINUX_DMA_BUF_EXT, null, &attrs) orelse {
                        rejectDmabuf(reg, slot.cmd.stream);
                        return;
                    };
                    gl.genTextures(1, &imp.tex0);
                    if (imp.tex0 == 0) {
                        releaseGlesImport(gl, egl, dpy, imp);
                        rejectDmabuf(reg, slot.cmd.stream);
                        return;
                    }

                    gl.activeTexture(GlProcs.GL_TEXTURE0);
                    gl.bindTexture(GlProcs.GL_TEXTURE_EXTERNAL_OES, imp.tex0);
                    gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_MIN_FILTER, filter);
                    gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_MAG_FILTER, filter);
                    gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
                    gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
                    img_target(GlProcs.GL_TEXTURE_EXTERNAL_OES, imp.img0.?);
                    cached = self.insertExt(gl, egl, dpy, reg, lookup.key, extDesc(frame, filter), imp);
                }
                defer if (!cached) releaseGlesImport(gl, egl, dpy, imp);

                if (dma.fence_fd >= 0) waitDmabufFence(gl, egl, dpy, dma.fence_fd);

                gl.activeTexture(GlProcs.GL_TEXTURE0);
                gl.bindTexture(GlProcs.GL_TEXTURE_EXTERNAL_OES, imp.tex0);
                bindOesUniformsAndDraw(gl, oes_prog, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, rot, mir, frame.color_space, pipeline, slot, frame);
                gl.bindTexture(GlProcs.GL_TEXTURE_EXTERNAL_OES, 0);
            },
            .ahardware_buffer => |ahb| {
                const oes_prog = self.ensureExternalOes(gl) orelse return;
                const dpy = egl_display orelse (if (egl.getCurrentDisplay) |gcd| gcd() else null) orelse return;
                const get_cb = egl.getNativeClientBufferANDROID orelse return;
                const create_img = egl.createImageKHR orelse return;
                const img_target = gl.eglImageTargetTexture2DOES orelse return;

                const lookup = self.beginExtFrame(gl, egl, dpy, reg, slot.cmd.stream, frame, filter);
                var imp: GlesImport = lookup.hit orelse .{};
                var cached = lookup.hit != null;
                if (!cached) {
                    const client_buf = get_cb(ahb.buffer) orelse return;
                    const attrs = [_]i32{EglProcs.EGL_NONE};
                    imp.img0 = create_img(dpy, EglProcs.EGL_NO_CONTEXT, EglProcs.EGL_NATIVE_BUFFER_ANDROID, client_buf, &attrs) orelse return;
                    gl.genTextures(1, &imp.tex0);
                    if (imp.tex0 == 0) {
                        releaseGlesImport(gl, egl, dpy, imp);
                        return;
                    }

                    gl.activeTexture(GlProcs.GL_TEXTURE0);
                    gl.bindTexture(GlProcs.GL_TEXTURE_EXTERNAL_OES, imp.tex0);
                    gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_MIN_FILTER, filter);
                    gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_MAG_FILTER, filter);
                    gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
                    gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
                    img_target(GlProcs.GL_TEXTURE_EXTERNAL_OES, imp.img0.?);
                    cached = self.insertExt(gl, egl, dpy, reg, lookup.key, extDesc(frame, filter), imp);
                }
                defer if (!cached) releaseGlesImport(gl, egl, dpy, imp);

                gl.activeTexture(GlProcs.GL_TEXTURE0);
                gl.bindTexture(GlProcs.GL_TEXTURE_EXTERNAL_OES, imp.tex0);
                bindOesUniformsAndDraw(gl, oes_prog, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, rot, mir, frame.color_space, pipeline, slot, frame);
                gl.bindTexture(GlProcs.GL_TEXTURE_EXTERNAL_OES, 0);
            },
            .dxgi_shared => |dxgi| {
                if (comptime builtin.target.os.tag != .windows) return;
                const dpy = egl_display orelse (if (egl.getCurrentDisplay) |gcd| gcd() else null) orelse return;
                const d3d_dev = egl.queryAngleD3D11Device(dpy) orelse return;
                const create_img = egl.createImageKHR orelse return;
                const img_target = gl.eglImageTargetTexture2DOES orelse return;

                const biplanar = dxgi.format == .nv12 or dxgi.format == .p010;
                const lookup = self.beginExtFrame(gl, egl, dpy, reg, slot.cmd.stream, frame, filter);
                var imp: GlesImport = lookup.hit orelse .{};
                var cached = lookup.hit != null;
                if (!cached) {
                    imp.opened = win_d3d11.openSharedTexture(d3d_dev, dxgi.handle, dxgi.keyed_mutex) orelse return;
                }
                defer if (!cached) releaseGlesImport(gl, egl, dpy, imp);
                const opened = imp.opened.?;
                if (!opened.acquire()) return;
                defer {
                    gl.flush();
                    opened.releaseSync();
                }

                if (!cached) {
                    if (biplanar) {
                        const attrs0 = [_]i32{ EglProcs.EGL_D3D11_TEXTURE_PLANE_ANGLE, 0, EglProcs.EGL_NONE };
                        const attrs1 = [_]i32{ EglProcs.EGL_D3D11_TEXTURE_PLANE_ANGLE, 1, EglProcs.EGL_NONE };
                        imp.img0 = create_img(dpy, EglProcs.EGL_NO_CONTEXT, EglProcs.EGL_D3D_TEXTURE_ANGLE, opened.tex, &attrs0) orelse return;
                        imp.img1 = create_img(dpy, EglProcs.EGL_NO_CONTEXT, EglProcs.EGL_D3D_TEXTURE_ANGLE, opened.tex, &attrs1) orelse return;
                        gl.genTextures(1, &imp.tex0);
                        gl.genTextures(1, &imp.tex1);
                        if (imp.tex0 == 0 or imp.tex1 == 0) return;

                        gl.activeTexture(GlProcs.GL_TEXTURE0);
                        gl.bindTexture(GlProcs.GL_TEXTURE_2D, imp.tex0);
                        setupTex2DParams(gl, filter);
                        img_target(GlProcs.GL_TEXTURE_2D, imp.img0.?);

                        gl.activeTexture(GlProcs.GL_TEXTURE1);
                        gl.bindTexture(GlProcs.GL_TEXTURE_2D, imp.tex1);
                        setupTex2DParams(gl, filter);
                        img_target(GlProcs.GL_TEXTURE_2D, imp.img1.?);
                    } else {
                        const attrs = [_]i32{EglProcs.EGL_NONE};
                        imp.img0 = create_img(dpy, EglProcs.EGL_NO_CONTEXT, EglProcs.EGL_D3D_TEXTURE_ANGLE, opened.tex, &attrs) orelse return;
                        gl.genTextures(1, &imp.tex0);
                        if (imp.tex0 == 0) return;

                        gl.activeTexture(GlProcs.GL_TEXTURE0);
                        gl.bindTexture(GlProcs.GL_TEXTURE_2D, imp.tex0);
                        setupTex2DParams(gl, filter);
                        img_target(GlProcs.GL_TEXTURE_2D, imp.img0.?);
                    }
                    cached = self.insertExt(gl, egl, dpy, reg, lookup.key, extDesc(frame, filter), imp);
                }

                const p = self.planar.?;
                if (biplanar) {
                    gl.activeTexture(GlProcs.GL_TEXTURE0);
                    gl.bindTexture(GlProcs.GL_TEXTURE_2D, imp.tex0);
                    gl.activeTexture(GlProcs.GL_TEXTURE1);
                    gl.bindTexture(GlProcs.GL_TEXTURE_2D, imp.tex1);
                    const mode: i32 = if (dxgi.format == .p010) 3 else 1;
                    const p010_scale: f32 = if (dxgi.format == .p010) (65535.0 / 64.0) else 1.0;
                    bindPlanarUniformsAndDraw(gl, p, mode, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir, 0, frame.color_space, pipeline, p010_scale, slot, frame);
                } else {
                    gl.activeTexture(GlProcs.GL_TEXTURE0);
                    gl.bindTexture(GlProcs.GL_TEXTURE_2D, imp.tex0);
                    bindPlanarUniformsAndDraw(gl, p, 0, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir, 0, frame.color_space, pipeline, 1.0, slot, frame);
                }
            },
            .cpu => |cpu| {
                self.drawCpuQuad(gl, cpu, frame.width, frame.height, filter, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir, frame.color_space, pipeline, slot, frame);
            },
            .iosurface => {},
        }
    }

    fn uploadP010PlaneF16(
        gl: GlProcs,
        internal_fmt: u32,
        format: u32,
        components: u32,
        w: u32,
        h: u32,
        src_bytes: []const u8,
        stride_bytes: u32,
    ) bool {
        const min_row = @as(usize, w) * @as(usize, components) * 2;
        const row_stride: usize = if (stride_bytes >= min_row) stride_bytes else min_row;
        if (src_bytes.len < row_stride * (@as(usize, h) - 1) + min_row) return false;

        gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, 0);
        gl.texImage2D(GlProcs.GL_TEXTURE_2D, 0, @intCast(internal_fmt), @intCast(w), @intCast(h), 0, format, GlProcs.GL_HALF_FLOAT, null);

        var row_f16: [4096]u16 = undefined;
        const chunk_texels: u32 = @intCast(row_f16.len / components);
        var y: u32 = 0;
        while (y < h) : (y += 1) {
            const row_src = src_bytes[@as(usize, y) * row_stride ..];
            var x: u32 = 0;
            while (x < w) {
                const cw = @min(chunk_texels, w - x);
                const samples = @as(usize, cw) * @as(usize, components);
                const base_byte = @as(usize, x) * @as(usize, components) * 2;
                var i: usize = 0;
                while (i < samples) : (i += 1) {
                    const raw_u16 = std.mem.readInt(u16, row_src[base_byte + i * 2 ..][0..2], .little);
                    const s10: f16 = @floatFromInt(raw_u16 >> 6);
                    row_f16[i] = @bitCast(s10);
                }
                gl.texSubImage2D(
                    GlProcs.GL_TEXTURE_2D,
                    0,
                    @intCast(x),
                    @intCast(y),
                    @intCast(cw),
                    1,
                    format,
                    GlProcs.GL_HALF_FLOAT,
                    &row_f16,
                );
                x += cw;
            }
        }
        return true;
    }

    fn drawCpuQuad(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        cpu: ext.CpuPlanes,
        w: u32,
        h: u32,
        filter: i32,
        fw: f32,
        fh: f32,
        dst_x: f32,
        dst_y: f32,
        dst_w: f32,
        dst_h: f32,
        clip_x: f32,
        clip_y: f32,
        clip_w: f32,
        clip_h: f32,
        r_tl: f32,
        r_tr: f32,
        r_br: f32,
        r_bl: f32,
        cm: i32,
        fr: i32,
        rot: i32,
        mir: i32,
        src_cs: geom.ColorSpace,
        pipeline: geom.ColorPipeline,
        slot: compositor.PlannedExternalSlot,
        frame: ext.ExternalFrame,
    ) void {
        if (cpu.planes[0].len == 0 or w == 0 or h == 0) return;
        const p = self.planar.?;
        gl.pixelStorei(GlProcs.GL_UNPACK_ALIGNMENT, 1);
        defer gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, 0);

        switch (cpu.format) {
            .nv12 => {
                if (cpu.planes[1].len == 0 or w < 2 or h < 2) return;
                var t0: u32 = 0;
                var t1: u32 = 0;
                gl.genTextures(1, &t0);
                gl.genTextures(1, &t1);
                defer {
                    if (t0 != 0) gl.deleteTextures(1, &t0);
                    if (t1 != 0) gl.deleteTextures(1, &t1);
                }
                if (t0 == 0 or t1 == 0) return;

                const uv_w = (w + 1) / 2;
                const uv_h = (h + 1) / 2;

                gl.activeTexture(GlProcs.GL_TEXTURE0);
                gl.bindTexture(GlProcs.GL_TEXTURE_2D, t0);
                setupTex2DParams(gl, filter);
                gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, if (cpu.strides[0] > w) @intCast(cpu.strides[0]) else 0);
                gl.texImage2D(GlProcs.GL_TEXTURE_2D, 0, @intCast(GlProcs.GL_R8), @intCast(w), @intCast(h), 0, GlProcs.GL_RED, GlProcs.GL_UNSIGNED_BYTE, cpu.planes[0].ptr);

                gl.activeTexture(GlProcs.GL_TEXTURE1);
                gl.bindTexture(GlProcs.GL_TEXTURE_2D, t1);
                setupTex2DParams(gl, filter);
                gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, if (cpu.strides[1] > uv_w * 2) @intCast(cpu.strides[1] / 2) else 0);
                gl.texImage2D(GlProcs.GL_TEXTURE_2D, 0, @intCast(GlProcs.GL_RG8), @intCast(uv_w), @intCast(uv_h), 0, GlProcs.GL_RG, GlProcs.GL_UNSIGNED_BYTE, cpu.planes[1].ptr);

                bindPlanarUniformsAndDraw(gl, p, 1, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir, 0, src_cs, pipeline, 1.0, slot, frame);
            },
            .p010 => {
                if (cpu.planes[1].len == 0 or w < 2 or h < 2) return;
                var t0: u32 = 0;
                var t1: u32 = 0;
                gl.genTextures(1, &t0);
                gl.genTextures(1, &t1);
                defer {
                    if (t0 != 0) gl.deleteTextures(1, &t0);
                    if (t1 != 0) gl.deleteTextures(1, &t1);
                }
                if (t0 == 0 or t1 == 0) return;

                const uv_w = (w + 1) / 2;
                const uv_h = (h + 1) / 2;

                gl.activeTexture(GlProcs.GL_TEXTURE0);
                gl.bindTexture(GlProcs.GL_TEXTURE_2D, t0);
                setupTex2DParams(gl, filter);
                if (!uploadP010PlaneF16(gl, GlProcs.GL_R16F, GlProcs.GL_RED, 1, w, h, cpu.planes[0], cpu.strides[0])) return;

                gl.activeTexture(GlProcs.GL_TEXTURE1);
                gl.bindTexture(GlProcs.GL_TEXTURE_2D, t1);
                setupTex2DParams(gl, filter);
                if (!uploadP010PlaneF16(gl, GlProcs.GL_RG16F, GlProcs.GL_RG, 2, uv_w, uv_h, cpu.planes[1], cpu.strides[1])) return;

                bindPlanarUniformsAndDraw(gl, p, 3, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir, 0, src_cs, pipeline, 1.0, slot, frame);
            },
            .rgba8, .bgra8 => {
                var t0: u32 = 0;
                gl.genTextures(1, &t0);
                if (t0 == 0) return;
                defer gl.deleteTextures(1, &t0);

                gl.activeTexture(GlProcs.GL_TEXTURE0);
                gl.bindTexture(GlProcs.GL_TEXTURE_2D, t0);
                setupTex2DParams(gl, filter);
                gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, if (cpu.strides[0] > w * 4) @intCast(cpu.strides[0] / 4) else 0);
                const use_bgra_ext = cpu.format == .bgra8 and gl.hasExtension("GL_EXT_texture_format_BGRA8888");
                const src_fmt: u32 = if (use_bgra_ext) GlProcs.GL_BGRA_EXT else GlProcs.GL_RGBA;
                const internal_fmt: i32 = if (use_bgra_ext) @intCast(GlProcs.GL_BGRA_EXT) else @intCast(GlProcs.GL_RGBA8);
                const swizzle_rb: i32 = if (cpu.format == .bgra8 and !use_bgra_ext) 1 else 0;
                gl.texImage2D(GlProcs.GL_TEXTURE_2D, 0, internal_fmt, @intCast(w), @intCast(h), 0, src_fmt, GlProcs.GL_UNSIGNED_BYTE, cpu.planes[0].ptr);

                bindPlanarUniformsAndDraw(gl, p, 0, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir, swizzle_rb, src_cs, pipeline, 1.0, slot, frame);
            },
            .rgba16f => {
                var t0: u32 = 0;
                gl.genTextures(1, &t0);
                if (t0 == 0) return;
                defer gl.deleteTextures(1, &t0);

                gl.activeTexture(GlProcs.GL_TEXTURE0);
                gl.bindTexture(GlProcs.GL_TEXTURE_2D, t0);
                setupTex2DParams(gl, filter);
                gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, if (cpu.strides[0] > w * 8 and cpu.strides[0] % 8 == 0) @intCast(cpu.strides[0] / 8) else 0);
                gl.texImage2D(GlProcs.GL_TEXTURE_2D, 0, @intCast(GlProcs.GL_RGBA16F), @intCast(w), @intCast(h), 0, GlProcs.GL_RGBA, GlProcs.GL_HALF_FLOAT, cpu.planes[0].ptr);

                bindPlanarUniformsAndDraw(gl, p, 0, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir, 0, src_cs, pipeline, 1.0, slot, frame);
            },
        }
    }
};

fn setupTex2DParams(gl: GlProcs, filter: i32) void {
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
}

fn bindOesUniformsAndDraw(
    gl: GlProcs,
    p: ProgramUniforms,
    fw: f32,
    fh: f32,
    dst_x: f32,
    dst_y: f32,
    dst_w: f32,
    dst_h: f32,
    clip_x: f32,
    clip_y: f32,
    clip_w: f32,
    clip_h: f32,
    r_tl: f32,
    r_tr: f32,
    r_br: f32,
    r_bl: f32,
    rot: i32,
    mir: i32,
    src_cs: geom.ColorSpace,
    pipeline: geom.ColorPipeline,
    slot: compositor.PlannedExternalSlot,
    frame: ext.ExternalFrame,
) void {
    gl.useProgram(p.prog);
    GlesVideoCompositor.setAlphaUniforms(gl, p, slot, frame);
    gl.uniform2f(p.u_viewport, fw, fh);
    gl.uniform4f(p.u_dst_rect, dst_x, dst_y, dst_w, dst_h);
    gl.uniform4f(p.u_clip_rect, clip_x, clip_y, clip_w, clip_h);
    gl.uniform4f(p.u_radii, r_tl, r_tr, r_br, r_bl);
    gl.uniform1i(p.u_rotation, rot);
    gl.uniform1i(p.u_mirror_x, mir);
    if (p.u_src_primaries >= 0) gl.uniform1i(p.u_src_primaries, @intCast(@backingInt(src_cs.primaries)));
    if (p.u_src_transfer >= 0) gl.uniform1i(p.u_src_transfer, @intCast(@backingInt(src_cs.transfer)));
    if (p.u_dst_primaries >= 0) gl.uniform1i(p.u_dst_primaries, @intCast(@backingInt(pipeline.primaries)));
    if (p.u_dst_transfer >= 0) gl.uniform1i(p.u_dst_transfer, @intCast(@backingInt(pipeline.transfer)));
    if (gl.uniform1f) |u1f| {
        if (p.u_sdr_white_nits >= 0) u1f(p.u_sdr_white_nits, pipeline.effectiveSdrWhiteNits());
        if (p.u_max_headroom >= 0) u1f(p.u_max_headroom, pipeline.effectiveHeadroom());
    }
    gl.uniform1i(p.u_tex0, 0);
    gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);
}

fn bindPlanarUniformsAndDraw(
    gl: GlProcs,
    p: ProgramUniforms,
    mode: i32,
    fw: f32,
    fh: f32,
    dst_x: f32,
    dst_y: f32,
    dst_w: f32,
    dst_h: f32,
    clip_x: f32,
    clip_y: f32,
    clip_w: f32,
    clip_h: f32,
    r_tl: f32,
    r_tr: f32,
    r_br: f32,
    r_bl: f32,
    cm: i32,
    fr: i32,
    rot: i32,
    mir: i32,
    swizzle_rb: i32,
    src_cs: geom.ColorSpace,
    pipeline: geom.ColorPipeline,
    p010_scale: f32,
    slot: compositor.PlannedExternalSlot,
    frame: ext.ExternalFrame,
) void {
    gl.useProgram(p.prog);
    GlesVideoCompositor.setAlphaUniforms(gl, p, slot, frame);
    gl.uniform2f(p.u_viewport, fw, fh);
    gl.uniform4f(p.u_dst_rect, dst_x, dst_y, dst_w, dst_h);
    gl.uniform4f(p.u_clip_rect, clip_x, clip_y, clip_w, clip_h);
    gl.uniform4f(p.u_radii, r_tl, r_tr, r_br, r_bl);
    gl.uniform1i(p.u_mode, mode);
    gl.uniform1i(p.u_color_matrix, cm);
    gl.uniform1i(p.u_full_range, fr);
    gl.uniform1i(p.u_rotation, rot);
    gl.uniform1i(p.u_mirror_x, mir);
    if (p.u_swizzle_rb >= 0) gl.uniform1i(p.u_swizzle_rb, swizzle_rb);
    if (p.u_src_primaries >= 0) gl.uniform1i(p.u_src_primaries, @intCast(@backingInt(src_cs.primaries)));
    if (p.u_src_transfer >= 0) gl.uniform1i(p.u_src_transfer, @intCast(@backingInt(src_cs.transfer)));
    if (p.u_dst_primaries >= 0) gl.uniform1i(p.u_dst_primaries, @intCast(@backingInt(pipeline.primaries)));
    if (p.u_dst_transfer >= 0) gl.uniform1i(p.u_dst_transfer, @intCast(@backingInt(pipeline.transfer)));
    if (p.u_backing_linear >= 0) gl.uniform1i(p.u_backing_linear, 0);
    if (gl.uniform1f) |u1f| {
        if (p.u_sdr_white_nits >= 0) u1f(p.u_sdr_white_nits, pipeline.effectiveSdrWhiteNits());
        if (p.u_max_headroom >= 0) u1f(p.u_max_headroom, pipeline.effectiveHeadroom());
        if (p.u_p010_scale >= 0) u1f(p.u_p010_scale, p010_scale);
    }
    gl.uniform1i(p.u_tex0, 0);
    if (p.u_tex1 >= 0) gl.uniform1i(p.u_tex1, if (mode == 1 or mode == 3) 1 else 0);
    gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);
}

/// Convert physical top-left tile coordinates to bottom-left OpenGL `glBlitFramebuffer` coordinates.
pub const GlBlitCoords = struct {
    src_x0: i32,
    src_y0: i32,
    src_x1: i32,
    src_y1: i32,
    dst_x0: i32,
    dst_y0: i32,
    dst_x1: i32,
    dst_y1: i32,
};

pub fn computeGlBlitCoords(full_h: i32, tile_fbo_h: i32, tile: compositor.TileRects) GlBlitCoords {
    const sx = tile.srcX();
    const sy = tile.srcY();
    return .{
        .src_x0 = sx,
        .src_y0 = tile_fbo_h - (sy + tile.copy_h),
        .src_x1 = sx + tile.copy_w,
        .src_y1 = tile_fbo_h - sy,
        .dst_x0 = tile.copy_x,
        .dst_y0 = full_h - (tile.copy_y + tile.copy_h),
        .dst_x1 = tile.copy_x + tile.copy_w,
        .dst_y1 = full_h - tile.copy_y,
    };
}

test "hasToken and computeGlBlitCoords Y-inversion" {
    try std.testing.expect(hasToken("GL_OES_EGL_image GL_OES_EGL_image_external_essl3 GL_EXT_bgra", "GL_OES_EGL_image_external_essl3"));
    try std.testing.expect(!hasToken("GL_OES_EGL_image GL_OES_EGL_image_external", "GL_OES_EGL_image_external_essl3"));

    const tile = compositor.TileRects{
        .render_x = 10,
        .render_y = 20,
        .render_w = 100,
        .render_h = 80,
        .copy_x = 12,
        .copy_y = 24,
        .copy_w = 90,
        .copy_h = 70,
        .atlas_x = 0,
        .atlas_y = 0,
    };
    const bc = computeGlBlitCoords(1000, 128, tile);
    try std.testing.expectEqual(@as(i32, 2), bc.src_x0);
    try std.testing.expectEqual(@as(i32, 128 - 74), bc.src_y0);
    try std.testing.expectEqual(@as(i32, 1000 - 94), bc.dst_y0);
    try std.testing.expectEqual(@as(i32, 1000 - 24), bc.dst_y1);
}

test "buildDmabufEglAttrs holds 4 planes with modifiers, NV12 hints, and EGL_NONE" {
    var attrs: [dmabuf_egl_attrs_len]i32 = undefined;
    const dma: @FieldType(ext.PlatformBuffer, "dmabuf") = .{
        .fourcc = 0x3231564E,
        .modifier = 0x0100000000000001,
        .planes = .{
            .{ .fd = 10, .offset = 0, .stride = 1920 },
            .{ .fd = 11, .offset = 1920 * 1080, .stride = 1920 },
            .{ .fd = 12, .offset = 0, .stride = 960 },
            .{ .fd = 13, .offset = 0, .stride = 960 },
        },
        .plane_count = 4,
        .format = .nv12,
    };
    const n = buildDmabufEglAttrs(1920, 1080, dma, .{ .matrix = .bt709, .range = .limited }, true, &attrs);
    try std.testing.expect(n < attrs.len);
    try std.testing.expectEqual(@as(usize, 50), n);
    try std.testing.expectEqual(EglProcs.EGL_NONE, attrs[n]);
}

pub fn classifyGlEglError(gl_err: u32, reset_status: u32, egl_err: i32) ?scheduler.PresentError {
    if (reset_status != GlProcs.GL_NO_ERROR or
        gl_err == GlProcs.GL_CONTEXT_LOST or
        egl_err == EglProcs.EGL_CONTEXT_LOST or
        egl_err == EglProcs.EGL_BAD_CONTEXT)
    {
        return error.DeviceLost;
    }
    if (egl_err == EglProcs.EGL_BAD_SURFACE or egl_err == EglProcs.EGL_BAD_NATIVE_WINDOW) {
        return error.SwapchainOutOfDate;
    }
    return null;
}

test "P3: GLES/EGL context and surface lost classification" {
    try std.testing.expectEqual(@as(?scheduler.PresentError, null), classifyGlEglError(GlProcs.GL_NO_ERROR, GlProcs.GL_NO_ERROR, EglProcs.EGL_SUCCESS));
    try std.testing.expectEqual(@as(?scheduler.PresentError, error.DeviceLost), classifyGlEglError(GlProcs.GL_CONTEXT_LOST, GlProcs.GL_NO_ERROR, EglProcs.EGL_SUCCESS));
    try std.testing.expectEqual(@as(?scheduler.PresentError, error.DeviceLost), classifyGlEglError(GlProcs.GL_NO_ERROR, GlProcs.GL_GUILTY_CONTEXT_RESET, EglProcs.EGL_SUCCESS));
    try std.testing.expectEqual(@as(?scheduler.PresentError, error.DeviceLost), classifyGlEglError(GlProcs.GL_NO_ERROR, GlProcs.GL_NO_ERROR, EglProcs.EGL_CONTEXT_LOST));
    try std.testing.expectEqual(@as(?scheduler.PresentError, error.DeviceLost), classifyGlEglError(GlProcs.GL_NO_ERROR, GlProcs.GL_NO_ERROR, EglProcs.EGL_BAD_CONTEXT));
    try std.testing.expectEqual(@as(?scheduler.PresentError, error.SwapchainOutOfDate), classifyGlEglError(GlProcs.GL_NO_ERROR, GlProcs.GL_NO_ERROR, EglProcs.EGL_BAD_SURFACE));
    try std.testing.expectEqual(@as(?scheduler.PresentError, error.SwapchainOutOfDate), classifyGlEglError(GlProcs.GL_NO_ERROR, GlProcs.GL_NO_ERROR, EglProcs.EGL_BAD_NATIVE_WINDOW));
}

test "EglProcs: DRM render node checks device extensions and native fence enums" {
    try std.testing.expectEqual(@as(u32, 0x3144), EglProcs.EGL_SYNC_NATIVE_FENCE_ANDROID);
    try std.testing.expectEqual(@as(i32, 0x3145), EglProcs.EGL_SYNC_NATIVE_FENCE_FD_ANDROID);

    const Mock = struct {
        var dummy_dpy: u8 = 0;
        var dummy_dev: u8 = 0;
        var dev_exts: [*:0]const u8 = "EGL_NV_device_cuda EGL_EXT_device_drm EGL_EXT_device_drm_render_node";

        fn queryDisplayString(_: ?*anyopaque, _: i32) callconv(.c) ?[*:0]const u8 {
            return "EGL_EXT_image_dma_buf_import EGL_EXT_image_dma_buf_import_modifiers";
        }

        fn queryDisplayAttrib(_: ?*anyopaque, attr: i32, out: *isize) callconv(.c) u32 {
            if (attr != EglProcs.EGL_DEVICE_EXT) return 0;
            out.* = @bitCast(@intFromPtr(&dummy_dev));
            return 1;
        }

        fn queryDeviceString(dev: ?*anyopaque, name: i32) callconv(.c) ?[*:0]const u8 {
            if (dev != @as(?*anyopaque, @ptrCast(&dummy_dev))) return null;
            if (name == EglProcs.EGL_EXTENSIONS) return dev_exts;
            if (name == EglProcs.EGL_DRM_RENDER_NODE_FILE_EXT) return "/dev/dri/renderD128";
            return null;
        }
    };

    const egl: EglProcs = .{
        .queryString = Mock.queryDisplayString,
        .queryDisplayAttribEXT = Mock.queryDisplayAttrib,
        .queryDeviceStringEXT = Mock.queryDeviceString,
    };
    const path = egl.queryDrmRenderNodePath(@ptrCast(&Mock.dummy_dpy)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("/dev/dri/renderD128", std.mem.span(path));

    Mock.dev_exts = "EGL_MESA_device_software";
    try std.testing.expectEqual(@as(?[*:0]const u8, null), egl.queryDrmRenderNodePath(@ptrCast(&Mock.dummy_dpy)));
}
