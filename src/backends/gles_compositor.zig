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
const ProcAddressFn = scheduler.ProcAddressFn;

pub const GlProcs = struct {
    pub const GL_FALSE: u8 = 0;
    pub const GL_TRUE: u8 = 1;
    pub const GL_ZERO: u32 = 0;
    pub const GL_ONE: u32 = 1;
    pub const GL_TRIANGLES: u32 = 0x0004;
    pub const GL_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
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
    pub const GL_RGBA32UI: u32 = 0x8D70;
    pub const GL_RGBA_INTEGER: u32 = 0x8D99;
    pub const GL_UNSIGNED_BYTE: u32 = 0x1401;
    pub const GL_UNSIGNED_INT: u32 = 0x1405;
    pub const GL_FLOAT: u32 = 0x1406;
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

    getError: ?*const fn () callconv(.c) i32 = null,
    getCurrentDisplay: ?*const fn () callconv(.c) ?*anyopaque = null,
    queryString: ?*const fn (?*anyopaque, i32) callconv(.c) ?[*:0]const u8 = null,
    createImageKHR: ?*const fn (?*anyopaque, ?*anyopaque, u32, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque = null,
    destroyImageKHR: ?*const fn (?*anyopaque, *anyopaque) callconv(.c) u32 = null,
    getNativeClientBufferANDROID: ?*const fn (*anyopaque) callconv(.c) ?*anyopaque = null,
    queryDisplayAttribEXT: ?*const fn (?*anyopaque, i32, *isize) callconv(.c) u32 = null,
    queryDeviceAttribEXT: ?*const fn (?*anyopaque, i32, *isize) callconv(.c) u32 = null,

    fn loadFn(comptime T: type, loader: ProcAddressFn, ctx: ?*anyopaque, name: [*:0]const u8) ?T {
        const ptr = loader(name, ctx) orelse return null;
        return @ptrCast(@alignCast(ptr));
    }

    pub fn load(loader: ProcAddressFn, ctx: ?*anyopaque) EglProcs {
        return .{
            .getError = loadFn(*const fn () callconv(.c) i32, loader, ctx, "eglGetError"),
            .getCurrentDisplay = loadFn(*const fn () callconv(.c) ?*anyopaque, loader, ctx, "eglGetCurrentDisplay"),
            .queryString = loadFn(*const fn (?*anyopaque, i32) callconv(.c) ?[*:0]const u8, loader, ctx, "eglQueryString"),
            .createImageKHR = loadFn(*const fn (?*anyopaque, ?*anyopaque, u32, ?*anyopaque, [*]const i32) callconv(.c) ?*anyopaque, loader, ctx, "eglCreateImageKHR"),
            .destroyImageKHR = loadFn(*const fn (?*anyopaque, *anyopaque) callconv(.c) u32, loader, ctx, "eglDestroyImageKHR"),
            .getNativeClientBufferANDROID = loadFn(*const fn (*anyopaque) callconv(.c) ?*anyopaque, loader, ctx, "eglGetNativeClientBufferANDROID"),
            .queryDisplayAttribEXT = loadFn(*const fn (?*anyopaque, i32, *isize) callconv(.c) u32, loader, ctx, "eglQueryDisplayAttribEXT"),
            .queryDeviceAttribEXT = loadFn(*const fn (?*anyopaque, i32, *isize) callconv(.c) u32, loader, ctx, "eglQueryDeviceAttribEXT"),
        };
    }

    pub fn hasExtension(self: EglProcs, egl_display: ?*anyopaque, needle: []const u8) bool {
        const qs = self.queryString orelse return false;
        const dpy = egl_display orelse (if (self.getCurrentDisplay) |gcd| gcd() else null) orelse return false;
        const all_cstr = qs(dpy, EGL_EXTENSIONS) orelse return false;
        return hasToken(std.mem.span(all_cstr), needle);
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
};

pub fn hasToken(haystack: []const u8, needle: []const u8) bool {
    var it = std.mem.tokenizeAny(u8, haystack, " \t\r\n");
    while (it.next()) |tok| {
        if (std.mem.eql(u8, tok, needle)) return true;
    }
    return false;
}

/// Probe runtime GLES + EGL extension strings and report zero-copy `ImportCaps`.
pub fn detectImportCaps(gl: GlProcs, egl: EglProcs, egl_display: ?*anyopaque) ext.ImportCaps {
    var caps: ext.ImportCaps = .{};
    const has_egl_image = egl.createImageKHR != null and egl.destroyImageKHR != null and gl.eglImageTargetTexture2DOES != null;
    if (!has_egl_image) return caps;

    const has_oes_ext = gl.hasExtension("GL_OES_EGL_image_external_essl3") or
        gl.hasExtension("GL_OES_EGL_image_external");

    if (has_oes_ext and egl.hasExtension(egl_display, "EGL_EXT_image_dma_buf_import")) {
        caps.dmabuf = true;
        caps.nv12 = true;
    }
    if (has_oes_ext and egl.getNativeClientBufferANDROID != null and
        egl.hasExtension(egl_display, "EGL_ANDROID_image_native_buffer"))
    {
        caps.ahardware_buffer = true;
        caps.nv12 = true;
    }
    if (builtin.target.os.tag == .windows) {
        if (egl.hasExtension(egl_display, "EGL_ANGLE_d3d_texture_client_buffer") and
            egl.queryAngleD3D11Device(egl_display) != null)
        {
            caps.dxgi_shared = true;
            caps.nv12 = true;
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
    if (dma.format == .nv12) {
        attrs[n] = EglProcs.EGL_YUV_COLOR_SPACE_HINT_EXT;
        attrs[n + 1] = if (color_space.matrix == .bt601) EglProcs.EGL_ITU_REC601_EXT else EglProcs.EGL_ITU_REC709_EXT;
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
    \\uniform sampler2D u_tex0;
    \\uniform sampler2D u_tex1;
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
    \\    out_color = texture(u_tex0, vec2(v_uv.x, 1.0 - v_uv.y));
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
    \\  if (u_mode == 0) {
    \\    vec4 c = texture(u_tex0, uv);
    \\    float a = c.a * cov;
    \\    out_color = vec4(c.rgb * a, a);
    \\    return;
    \\  }
    \\  float y_raw = texture(u_tex0, uv).r;
    \\  vec2 uv_raw = texture(u_tex1, uv).rg;
    \\  float y = (u_full_range == 0) ? (y_raw - (16.0 / 255.0)) * (255.0 / 219.0) : y_raw;
    \\  float cb = (u_full_range == 0) ? (uv_raw.x - (128.0 / 255.0)) * (255.0 / 224.0) : (uv_raw.x - (128.0 / 255.0));
    \\  float cr = (u_full_range == 0) ? (uv_raw.y - (128.0 / 255.0)) * (255.0 / 224.0) : (uv_raw.y - (128.0 / 255.0));
    \\  vec3 rgb = (u_color_matrix == 1)
    \\    ? vec3(y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb)
    \\    : vec3(y + 1.5748 * cr, y - 0.187324 * cb - 0.468124 * cr, y + 1.8556 * cb);
    \\  rgb = clamp(rgb, 0.0, 1.0);
    \\  out_color = vec4(rgb * cov, cov);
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
    \\uniform samplerExternalOES u_ext_tex;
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
    \\  vec4 c = texture(u_ext_tex, uv);
    \\  float a = c.a * cov;
    \\  out_color = vec4(c.rgb * a, a);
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

pub const GlesVideoCompositor = struct {
    planar: ?ProgramUniforms = null,
    external_oes: ?ProgramUniforms = null,
    oes_checked: bool = false,
    empty_vao: u32 = 0,

    pub fn destroy(self: *GlesVideoCompositor, gl_opt: ?GlProcs) void {
        if (gl_opt) |gl| {
            if (self.planar) |p| gl.deleteProgram(p.prog);
            if (self.external_oes) |p| gl.deleteProgram(p.prog);
            if (self.empty_vao != 0) {
                if (gl.deleteVertexArrays) |dva| dva(1, &self.empty_vao);
            }
        }
        self.* = .{};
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
        if (self.empty_vao == 0) {
            if (gl.genVertexArrays) |gva| gva(1, &self.empty_vao);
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

    /// Copy persistent 1x UI `backing_gl_tex` directly onto `target_fbo` (works on both
    /// single-sampled and multisampled default framebuffers without `glBlitFramebuffer` restrictions).
    pub fn presentBackingOnly(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        backing_gl_tex: u32,
        target_fbo: u32,
        full_w: i32,
        full_h: i32,
    ) bool {
        if (backing_gl_tex == 0 or full_w <= 0 or full_h <= 0) return false;
        if (!self.ensureReady(gl)) return false;

        const guard = GlStateGuard.capture(gl);
        defer guard.restore(gl);

        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, target_fbo);
        gl.viewport(0, 0, full_w, full_h);
        gl.colorMask(1, 1, 1, 1);
        gl.disable(GlProcs.GL_SCISSOR_TEST);
        gl.disable(GlProcs.GL_DEPTH_TEST);
        gl.disable(GlProcs.GL_STENCIL_TEST);
        gl.disable(GlProcs.GL_CULL_FACE);
        gl.disable(GlProcs.GL_BLEND);
        if (gl.bindVertexArray) |bva| bva(self.empty_vao);

        const fw: f32 = @floatFromInt(full_w);
        const fh: f32 = @floatFromInt(full_h);
        const p = self.planar.?;
        gl.useProgram(p.prog);
        gl.uniform2f(p.u_viewport, fw, fh);
        gl.uniform4f(p.u_dst_rect, 0, 0, fw, fh);
        gl.uniform1i(p.u_mode, 2);
        gl.uniform1i(p.u_tex0, 0);
        if (p.u_tex1 >= 0) gl.uniform1i(p.u_tex1, 0);
        gl.activeTexture(GlProcs.GL_TEXTURE0);
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, backing_gl_tex);
        gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);

        return true;
    }

    /// Composite all `.present_underlay` external streams + persistent 1x UI `backing_gl_tex`
    /// directly onto `target_fbo` (typically `FBO 0`).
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
        if (backing_gl_tex == 0 or full_w <= 0 or full_h <= 0) return false;
        if (!self.ensureReady(gl)) return false;

        const guard = GlStateGuard.capture(gl);
        defer guard.restore(gl);

        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, target_fbo);
        gl.viewport(0, 0, full_w, full_h);
        gl.colorMask(1, 1, 1, 1);
        gl.disable(GlProcs.GL_SCISSOR_TEST);
        gl.disable(GlProcs.GL_DEPTH_TEST);
        gl.disable(GlProcs.GL_STENCIL_TEST);
        gl.disable(GlProcs.GL_CULL_FACE);
        gl.enable(GlProcs.GL_BLEND);
        gl.blendEquation(GlProcs.GL_FUNC_ADD);
        gl.blendFuncSeparate(GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA, GlProcs.GL_ONE, GlProcs.GL_ONE_MINUS_SRC_ALPHA);
        if (gl.bindVertexArray) |bva| bva(self.empty_vao);

        gl.clearColor(0, 0, 0, 0);
        gl.clear(GlProcs.GL_COLOR_BUFFER_BIT);

        const fw: f32 = @floatFromInt(full_w);
        const fh: f32 = @floatFromInt(full_h);

        for (slots) |slot| {
            if (slot.mode != .present_underlay) continue;
            const acq = reg.acquireForPresent(slot.cmd.stream, window_id, present_seq) orelse continue;
            self.drawExternalQuad(gl, egl, egl_display, acq.frame, slot, paint_scale, fw, fh);
        }

        // Overlay persistent 1x UI backing FBO texture (`mode = 2`, flips FBO Y=0).
        const p = self.planar.?;
        gl.useProgram(p.prog);
        gl.uniform2f(p.u_viewport, fw, fh);
        gl.uniform4f(p.u_dst_rect, 0, 0, fw, fh);
        gl.uniform1i(p.u_mode, 2);
        gl.uniform1i(p.u_tex0, 0);
        if (p.u_tex1 >= 0) gl.uniform1i(p.u_tex1, 0);
        gl.activeTexture(GlProcs.GL_TEXTURE0);
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, backing_gl_tex);
        gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);

        return true;
    }

    /// Stage a hardware-backed `ExternalFrame` (`dmabuf`, `ahardware_buffer`, or ANGLE `dxgi_shared`)
    /// into caller-owned top-down RGBA8 bytes for `.inline_dl` optical fallback (e.g. BackdropFilter
    /// blur or fractional opacity over hardware video) instead of silently dropping the frame.
    pub fn stageExternalToRgba(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        egl: EglProcs,
        egl_display: ?*anyopaque,
        frame: ext.ExternalFrame,
        dst_rgba: []u8,
    ) bool {
        const read_px = gl.readPixels orelse return false;
        if (frame.width == 0 or frame.height == 0) return false;
        const row_bytes = std.math.mul(usize, frame.width, 4) catch return false;
        const need = std.math.mul(usize, row_bytes, frame.height) catch return false;
        if (dst_rgba.len < need) return false;
        if (!self.ensureReady(gl)) return false;

        const guard = GlStateGuard.capture(gl);
        defer guard.restore(gl);

        var tex: u32 = 0;
        var fbo: u32 = 0;
        gl.genTextures(1, &tex);
        if (tex == 0) return false;
        defer gl.deleteTextures(1, &tex);

        gl.activeTexture(GlProcs.GL_TEXTURE0);
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, tex);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, GlProcs.GL_NEAREST);
        gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, GlProcs.GL_NEAREST);
        gl.texImage2D(
            GlProcs.GL_TEXTURE_2D,
            0,
            @intCast(GlProcs.GL_RGBA8),
            @intCast(frame.width),
            @intCast(frame.height),
            0,
            GlProcs.GL_RGBA,
            GlProcs.GL_UNSIGNED_BYTE,
            null,
        );

        gl.genFramebuffers(1, &fbo);
        if (fbo == 0) return false;
        defer gl.deleteFramebuffers(1, &fbo);

        gl.bindFramebuffer(GlProcs.GL_FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(GlProcs.GL_FRAMEBUFFER, GlProcs.GL_COLOR_ATTACHMENT0, GlProcs.GL_TEXTURE_2D, tex, 0);
        if (gl.checkFramebufferStatus(GlProcs.GL_FRAMEBUFFER) != GlProcs.GL_FRAMEBUFFER_COMPLETE) return false;

        gl.viewport(0, 0, @intCast(frame.width), @intCast(frame.height));
        gl.disable(GlProcs.GL_SCISSOR_TEST);
        gl.disable(GlProcs.GL_DEPTH_TEST);
        gl.disable(GlProcs.GL_STENCIL_TEST);
        gl.disable(GlProcs.GL_CULL_FACE);
        gl.disable(GlProcs.GL_BLEND);
        gl.colorMask(1, 1, 1, 1);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(GlProcs.GL_COLOR_BUFFER_BIT);
        if (gl.bindVertexArray) |bva| bva(self.empty_vao);
        if (gl.bindSampler) |bs| {
            bs(0, 0);
            bs(1, 0);
        }

        const fw: f32 = @floatFromInt(frame.width);
        const fh: f32 = @floatFromInt(frame.height);
        const full_rect = geom.Rect{ .x = 0, .y = 0, .w = fw, .h = fh };
        const fake_slot = compositor.PlannedExternalSlot{
            .layer_id = 0,
            .cmd = .{ .stream = .invalid, .dst = full_rect, .sampling = .nearest },
            .world_rect = full_rect,
            .clip_rrect = .{ .rect = full_rect },
            .opacity = 1.0,
            .mode = .present_underlay,
        };
        self.drawExternalQuad(gl, egl, egl_display, frame, fake_slot, 1.0, fw, fh);

        gl.pixelStorei(GlProcs.GL_PACK_ALIGNMENT, 1);
        read_px(0, 0, @intCast(frame.width), @intCast(frame.height), GlProcs.GL_RGBA, GlProcs.GL_UNSIGNED_BYTE, dst_rgba.ptr);

        // OpenGL FBO origin is bottom-left while `drawExternalQuad` renders top-down into NDC +Y -> flip rows.
        var y_top: usize = 0;
        var y_bot: usize = @as(usize, frame.height) - 1;
        while (y_top < y_bot) : ({
            y_top += 1;
            y_bot -= 1;
        }) {
            const top_row = dst_rgba[y_top * row_bytes ..][0..row_bytes];
            const bot_row = dst_rgba[y_bot * row_bytes ..][0..row_bytes];
            for (top_row, bot_row) |*a, *b| {
                const tmp = a.*;
                a.* = b.*;
                b.* = tmp;
            }
        }
        return true;
    }

    fn drawExternalQuad(
        self: *GlesVideoCompositor,
        gl: GlProcs,
        egl: EglProcs,
        egl_display: ?*anyopaque,
        frame: ext.ExternalFrame,
        slot: compositor.PlannedExternalSlot,
        scale: f32,
        fw: f32,
        fh: f32,
    ) void {
        const filter: i32 = if (slot.cmd.sampling == .nearest) GlProcs.GL_NEAREST else GlProcs.GL_LINEAR;
        const dst_x = slot.world_rect.x * scale;
        const dst_y = slot.world_rect.y * scale;
        const dst_w = slot.world_rect.w * scale;
        const dst_h = slot.world_rect.h * scale;
        const clip_x = slot.clip_rrect.rect.x * scale;
        const clip_y = slot.clip_rrect.rect.y * scale;
        const clip_w = slot.clip_rrect.rect.w * scale;
        const clip_h = slot.clip_rrect.rect.h * scale;
        const r_tl = slot.clip_rrect.radii.top_left * scale;
        const r_tr = slot.clip_rrect.radii.top_right * scale;
        const r_br = slot.clip_rrect.radii.bottom_right * scale;
        const r_bl = slot.clip_rrect.radii.bottom_left * scale;
        const rot: i32 = @intCast(@backingInt(slot.cmd.rotation));
        const mir: i32 = if (slot.cmd.mirror_x) 1 else 0;
        const cm: i32 = if (frame.color_space.matrix == .bt601) 1 else 0;
        const fr: i32 = if (frame.color_space.range == .full) 1 else 0;

        switch (frame.buffer) {
            .dmabuf => |dma| {
                const oes_prog = self.ensureExternalOes(gl) orelse return;
                const dpy = egl_display orelse (if (egl.getCurrentDisplay) |gcd| gcd() else null) orelse return;
                const create_img = egl.createImageKHR orelse return;
                const destroy_img = egl.destroyImageKHR orelse return;
                const img_target = gl.eglImageTargetTexture2DOES orelse return;
                if (dma.plane_count == 0 or dma.plane_count > 4) return;

                const has_mod = dma.modifier != EglProcs.DRM_FORMAT_MOD_INVALID and
                    egl.hasExtension(dpy, "EGL_EXT_image_dma_buf_import_modifiers");
                var attrs: [dmabuf_egl_attrs_len]i32 = undefined;
                _ = buildDmabufEglAttrs(frame.width, frame.height, dma, frame.color_space, has_mod, &attrs);

                const img = create_img(dpy, EglProcs.EGL_NO_CONTEXT, EglProcs.EGL_LINUX_DMA_BUF_EXT, null, &attrs) orelse return;
                defer _ = destroy_img(dpy, img);

                var oes_tex: u32 = 0;
                gl.genTextures(1, &oes_tex);
                if (oes_tex == 0) return;
                defer gl.deleteTextures(1, &oes_tex);

                gl.activeTexture(GlProcs.GL_TEXTURE0);
                gl.bindTexture(GlProcs.GL_TEXTURE_EXTERNAL_OES, oes_tex);
                gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_MIN_FILTER, filter);
                gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_MAG_FILTER, filter);
                gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
                gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
                img_target(GlProcs.GL_TEXTURE_EXTERNAL_OES, img);

                gl.useProgram(oes_prog.prog);
                gl.uniform2f(oes_prog.u_viewport, fw, fh);
                gl.uniform4f(oes_prog.u_dst_rect, dst_x, dst_y, dst_w, dst_h);
                gl.uniform4f(oes_prog.u_clip_rect, clip_x, clip_y, clip_w, clip_h);
                gl.uniform4f(oes_prog.u_radii, r_tl, r_tr, r_br, r_bl);
                gl.uniform1i(oes_prog.u_rotation, rot);
                gl.uniform1i(oes_prog.u_mirror_x, mir);
                gl.uniform1i(oes_prog.u_tex0, 0);
                gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);
                gl.bindTexture(GlProcs.GL_TEXTURE_EXTERNAL_OES, 0);
            },
            .ahardware_buffer => |ahb| {
                const oes_prog = self.ensureExternalOes(gl) orelse return;
                const dpy = egl_display orelse (if (egl.getCurrentDisplay) |gcd| gcd() else null) orelse return;
                const get_cb = egl.getNativeClientBufferANDROID orelse return;
                const create_img = egl.createImageKHR orelse return;
                const destroy_img = egl.destroyImageKHR orelse return;
                const img_target = gl.eglImageTargetTexture2DOES orelse return;

                const client_buf = get_cb(ahb.buffer) orelse return;
                const attrs = [_]i32{EglProcs.EGL_NONE};
                const img = create_img(dpy, EglProcs.EGL_NO_CONTEXT, EglProcs.EGL_NATIVE_BUFFER_ANDROID, client_buf, &attrs) orelse return;
                defer _ = destroy_img(dpy, img);

                var oes_tex: u32 = 0;
                gl.genTextures(1, &oes_tex);
                if (oes_tex == 0) return;
                defer gl.deleteTextures(1, &oes_tex);

                gl.activeTexture(GlProcs.GL_TEXTURE0);
                gl.bindTexture(GlProcs.GL_TEXTURE_EXTERNAL_OES, oes_tex);
                gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_MIN_FILTER, filter);
                gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_MAG_FILTER, filter);
                gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
                gl.texParameteri(GlProcs.GL_TEXTURE_EXTERNAL_OES, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
                img_target(GlProcs.GL_TEXTURE_EXTERNAL_OES, img);

                gl.useProgram(oes_prog.prog);
                gl.uniform2f(oes_prog.u_viewport, fw, fh);
                gl.uniform4f(oes_prog.u_dst_rect, dst_x, dst_y, dst_w, dst_h);
                gl.uniform4f(oes_prog.u_clip_rect, clip_x, clip_y, clip_w, clip_h);
                gl.uniform4f(oes_prog.u_radii, r_tl, r_tr, r_br, r_bl);
                gl.uniform1i(oes_prog.u_rotation, rot);
                gl.uniform1i(oes_prog.u_mirror_x, mir);
                gl.uniform1i(oes_prog.u_tex0, 0);
                gl.drawArrays(GlProcs.GL_TRIANGLES, 0, 6);
                gl.bindTexture(GlProcs.GL_TEXTURE_EXTERNAL_OES, 0);
            },
            .dxgi_shared => |dxgi| {
                if (comptime builtin.target.os.tag != .windows) return;
                const dpy = egl_display orelse (if (egl.getCurrentDisplay) |gcd| gcd() else null) orelse return;
                const d3d_dev = egl.queryAngleD3D11Device(dpy) orelse return;
                const create_img = egl.createImageKHR orelse return;
                const destroy_img = egl.destroyImageKHR orelse return;
                const img_target = gl.eglImageTargetTexture2DOES orelse return;

                const opened = win_d3d11.openSharedTexture(d3d_dev, dxgi.handle, dxgi.keyed_mutex) orelse return;
                defer opened.close();
                if (!opened.acquire()) return;
                defer {
                    gl.flush();
                    opened.releaseSync();
                }

                const p = self.planar.?;
                if (dxgi.format == .nv12) {
                    const attrs0 = [_]i32{ EglProcs.EGL_D3D11_TEXTURE_PLANE_ANGLE, 0, EglProcs.EGL_NONE };
                    const attrs1 = [_]i32{ EglProcs.EGL_D3D11_TEXTURE_PLANE_ANGLE, 1, EglProcs.EGL_NONE };
                    const img0 = create_img(dpy, EglProcs.EGL_NO_CONTEXT, EglProcs.EGL_D3D_TEXTURE_ANGLE, opened.tex, &attrs0) orelse return;
                    defer _ = destroy_img(dpy, img0);
                    const img1 = create_img(dpy, EglProcs.EGL_NO_CONTEXT, EglProcs.EGL_D3D_TEXTURE_ANGLE, opened.tex, &attrs1) orelse return;
                    defer _ = destroy_img(dpy, img1);

                    var t0: u32 = 0;
                    var t1: u32 = 0;
                    gl.genTextures(1, &t0);
                    gl.genTextures(1, &t1);
                    defer {
                        if (t0 != 0) gl.deleteTextures(1, &t0);
                        if (t1 != 0) gl.deleteTextures(1, &t1);
                    }
                    if (t0 == 0 or t1 == 0) return;

                    gl.activeTexture(GlProcs.GL_TEXTURE0);
                    gl.bindTexture(GlProcs.GL_TEXTURE_2D, t0);
                    setupTex2DParams(gl, filter);
                    img_target(GlProcs.GL_TEXTURE_2D, img0);

                    gl.activeTexture(GlProcs.GL_TEXTURE1);
                    gl.bindTexture(GlProcs.GL_TEXTURE_2D, t1);
                    setupTex2DParams(gl, filter);
                    img_target(GlProcs.GL_TEXTURE_2D, img1);

                    bindPlanarUniformsAndDraw(gl, p, 1, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir);
                } else {
                    const attrs = [_]i32{EglProcs.EGL_NONE};
                    const img = create_img(dpy, EglProcs.EGL_NO_CONTEXT, EglProcs.EGL_D3D_TEXTURE_ANGLE, opened.tex, &attrs) orelse return;
                    defer _ = destroy_img(dpy, img);

                    var t0: u32 = 0;
                    gl.genTextures(1, &t0);
                    if (t0 == 0) return;
                    defer gl.deleteTextures(1, &t0);

                    gl.activeTexture(GlProcs.GL_TEXTURE0);
                    gl.bindTexture(GlProcs.GL_TEXTURE_2D, t0);
                    setupTex2DParams(gl, filter);
                    img_target(GlProcs.GL_TEXTURE_2D, img);

                    bindPlanarUniformsAndDraw(gl, p, 0, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir);
                }
            },
            .cpu => |cpu| {
                self.drawCpuQuad(gl, cpu, frame.width, frame.height, filter, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir);
            },
            .iosurface => {},
        }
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
    ) void {
        if (cpu.planes[0].len == 0 or w == 0 or h == 0) return;
        const p = self.planar.?;
        gl.pixelStorei(GlProcs.GL_UNPACK_ALIGNMENT, 1);
        defer gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, 0);

        if (cpu.format == .nv12) {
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

            bindPlanarUniformsAndDraw(gl, p, 1, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir);
            return;
        }

        var t0: u32 = 0;
        gl.genTextures(1, &t0);
        if (t0 == 0) return;
        defer gl.deleteTextures(1, &t0);

        gl.activeTexture(GlProcs.GL_TEXTURE0);
        gl.bindTexture(GlProcs.GL_TEXTURE_2D, t0);
        setupTex2DParams(gl, filter);
        gl.pixelStorei(GlProcs.GL_UNPACK_ROW_LENGTH, if (cpu.strides[0] > w * 4) @intCast(cpu.strides[0] / 4) else 0);
        const src_fmt: u32 = if (cpu.format == .bgra8 and gl.hasExtension("GL_EXT_texture_format_BGRA8888"))
            GlProcs.GL_BGRA_EXT
        else
            GlProcs.GL_RGBA;
        gl.texImage2D(GlProcs.GL_TEXTURE_2D, 0, @intCast(src_fmt), @intCast(w), @intCast(h), 0, src_fmt, GlProcs.GL_UNSIGNED_BYTE, cpu.planes[0].ptr);

        bindPlanarUniformsAndDraw(gl, p, 0, fw, fh, dst_x, dst_y, dst_w, dst_h, clip_x, clip_y, clip_w, clip_h, r_tl, r_tr, r_br, r_bl, cm, fr, rot, mir);
    }
};

fn setupTex2DParams(gl: GlProcs, filter: i32) void {
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_S, GlProcs.GL_CLAMP_TO_EDGE);
    gl.texParameteri(GlProcs.GL_TEXTURE_2D, GlProcs.GL_TEXTURE_WRAP_T, GlProcs.GL_CLAMP_TO_EDGE);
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
) void {
    gl.useProgram(p.prog);
    gl.uniform2f(p.u_viewport, fw, fh);
    gl.uniform4f(p.u_dst_rect, dst_x, dst_y, dst_w, dst_h);
    gl.uniform4f(p.u_clip_rect, clip_x, clip_y, clip_w, clip_h);
    gl.uniform4f(p.u_radii, r_tl, r_tr, r_br, r_bl);
    gl.uniform1i(p.u_mode, mode);
    gl.uniform1i(p.u_color_matrix, cm);
    gl.uniform1i(p.u_full_range, fr);
    gl.uniform1i(p.u_rotation, rot);
    gl.uniform1i(p.u_mirror_x, mir);
    gl.uniform1i(p.u_tex0, 0);
    if (p.u_tex1 >= 0) gl.uniform1i(p.u_tex1, if (mode == 1) 1 else 0);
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
