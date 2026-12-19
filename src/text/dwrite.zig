//! Header-free Windows DirectWrite (`dwrite.dll`) COM bridge: system font lookup,
//! custom in-memory `IDWriteFontFileLoader` / `IDWriteFontFileStream`, shaping,
//! and `COLR`/`CPAL` color Emoji + grayscale glyph rasterization.

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("../core/ir.zig");
const types = @import("types.zig");
const ttf = @import("ttf.zig");
const Win32Fs = ttf.Win32Fs;

const is_win_dwrite = types.is_win_dwrite;
const win_cc = types.win_cc;

fn retainUniqueDwFaceLocal(list: *std.ArrayListUnmanaged(*anyopaque), gpa: std.mem.Allocator, ptr: *anyopaque) !void {
    for (list.items) |existing| {
        if (existing == ptr) {
            if (comptime is_win_dwrite) win_dwrite.comRelease(ptr);
            return;
        }
    }
    errdefer if (comptime is_win_dwrite) win_dwrite.comRelease(ptr);
    try list.append(gpa, ptr);
}

fn retainUniqueDwBlobLocal(list: *std.ArrayListUnmanaged(*win_dwrite.DwMemBlob), gpa: std.mem.Allocator, blob: *win_dwrite.DwMemBlob) !void {
    for (list.items) |existing| {
        if (existing == blob) return;
    }
    try list.append(gpa, blob);
    _ = blob.retain();
}

pub const win_dwrite = struct {
    pub const GUID = extern struct {
        Data1: u32,
        Data2: u16,
        Data3: u16,
        Data4: [8]u8,

        pub fn eql(a: GUID, b: GUID) bool {
            return a.Data1 == b.Data1 and a.Data2 == b.Data2 and a.Data3 == b.Data3 and std.mem.eql(u8, &a.Data4, &b.Data4);
        }
    };

    pub const IID_IUnknown = GUID{ .Data1 = 0x00000000, .Data2 = 0x0000, .Data3 = 0x0000, .Data4 = .{ 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46 } };
    pub const IID_IDWriteFactory = GUID{ .Data1 = 0xb859ee5a, .Data2 = 0xd838, .Data3 = 0x4b5b, .Data4 = .{ 0xa2, 0xe8, 0x1a, 0xdc, 0x7d, 0x93, 0xdb, 0x48 } };
    pub const IID_IDWriteFactory2 = GUID{ .Data1 = 0x0439fc60, .Data2 = 0xca44, .Data3 = 0x4994, .Data4 = .{ 0x8d, 0xee, 0x3a, 0x9a, 0xf7, 0xb7, 0x32, 0xec } };
    pub const IID_IDWriteFontFileLoader = GUID{ .Data1 = 0x727cad4e, .Data2 = 0xd6af, .Data3 = 0x4c9e, .Data4 = .{ 0x8a, 0x08, 0xd6, 0x95, 0xb1, 0x1c, 0xaa, 0x49 } };
    pub const IID_IDWriteFontFileStream = GUID{ .Data1 = 0x6d4865fe, .Data2 = 0x0ab8, .Data3 = 0x4d91, .Data4 = .{ 0x8f, 0x62, 0x5d, 0xd6, 0xbe, 0x34, 0xa3, 0xe0 } };
    pub const IID_IDWriteTextAnalysisSource = GUID{ .Data1 = 0x688e1a58, .Data2 = 0x5094, .Data3 = 0x47c8, .Data4 = .{ 0xad, 0xc8, 0xfb, 0xce, 0xa6, 0x0a, 0xe9, 0x2b } };
    pub const IID_IDWriteFontFace5 = GUID{ .Data1 = 0x98eff3a5, .Data2 = 0xb667, .Data3 = 0x479a, .Data4 = .{ 0xb1, 0x45, 0xe2, 0xfa, 0x5b, 0x9f, 0xdc, 0x29 } };

    pub const DWRITE_FONT_AXIS_VALUE = extern struct {
        axisTag: u32,
        value: f32,
    };

    pub const DWRITE_FONT_AXIS_RANGE = extern struct {
        axisTag: u32,
        minValue: f32,
        maxValue: f32,
    };

    const S_OK: i32 = 0;
    const E_NOINTERFACE: i32 = @bitCast(@as(u32, 0x80004002));
    const E_INVALIDARG: i32 = @bitCast(@as(u32, 0x80070057));
    const E_OUTOFMEMORY: i32 = @bitCast(@as(u32, 0x8007000E));
    const E_FAIL: i32 = @bitCast(@as(u32, 0x80004005));

    const DWRITE_TEXTURE_ALIASED_1x1: u32 = 0;
    const DWRITE_TEXTURE_CLEARTYPE_3x1: u32 = 1;
    const DWRITE_RENDERING_MODE_NATURAL_SYMMETRIC: u32 = 5;
    const DWRITE_MEASURING_MODE_NATURAL: u32 = 0;
    const DWRITE_GRID_FIT_MODE_DEFAULT: u32 = 0;
    const DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE: u32 = 1;
    const DWRITE_FONT_STRETCH_NORMAL: u32 = 5;
    const DWRITE_FONT_STYLE_NORMAL: u32 = 0;
    const DWRITE_FONT_STYLE_ITALIC: u32 = 2;
    const DWRITE_FONT_SIMULATIONS_NONE: u32 = 0;
    const DWRITE_FONT_SIMULATIONS_BOLD: u32 = 1;
    const DWRITE_FONT_SIMULATIONS_OBLIQUE: u32 = 2;

    pub const ComObj = extern struct {
        vtbl: [*]const *const anyopaque,
    };

    pub const RECT = extern struct {
        left: i32 = 0,
        top: i32 = 0,
        right: i32 = 0,
        bottom: i32 = 0,
    };

    pub const DWRITE_FONT_METRICS = extern struct {
        designUnitsPerEm: u16 = 1000,
        ascent: u16 = 800,
        descent: u16 = 200,
        lineGap: i16 = 0,
        capHeight: u16 = 0,
        xHeight: u16 = 0,
        underlinePosition: i16 = 0,
        underlineThickness: u16 = 0,
        strikethroughPosition: i16 = 0,
        strikethroughThickness: u16 = 0,
    };

    pub const DWRITE_GLYPH_METRICS = extern struct {
        leftSideBearing: i32 = 0,
        advanceWidth: u32 = 0,
        rightSideBearing: i32 = 0,
        topSideBearing: i32 = 0,
        advanceHeight: u32 = 0,
        bottomSideBearing: i32 = 0,
        verticalOriginY: i32 = 0,
    };

    pub const DWRITE_GLYPH_OFFSET = extern struct {
        advanceOffset: f32 = 0,
        ascenderOffset: f32 = 0,
    };

    pub const DWRITE_GLYPH_RUN = extern struct {
        fontFace: *ComObj,
        fontEmSize: f32,
        glyphCount: u32,
        glyphIndices: [*]const u16,
        glyphAdvances: ?[*]const f32 = null,
        glyphOffsets: ?[*]const DWRITE_GLYPH_OFFSET = null,
        isSideways: i32 = 0,
        bidiLevel: u32 = 0,
    };

    pub const DWRITE_COLOR_F = extern struct {
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    };

    pub const DWRITE_COLOR_GLYPH_RUN = extern struct {
        glyphRun: DWRITE_GLYPH_RUN,
        glyphRunDescription: ?*anyopaque,
        baselineOriginX: f32,
        baselineOriginY: f32,
        runColor: DWRITE_COLOR_F,
        paletteIndex: u16,
    };

    pub fn comAddRef(raw: ?*anyopaque) void {
        const obj: *ComObj = @ptrCast(@alignCast(raw orelse return));
        const fn_ptr: *const fn (*ComObj) callconv(win_cc) u32 = @ptrCast(@alignCast(obj.vtbl[1]));
        _ = fn_ptr(obj);
    }

    pub fn comRelease(raw: ?*anyopaque) void {
        const obj: *ComObj = @ptrCast(@alignCast(raw orelse return));
        const fn_ptr: *const fn (*ComObj) callconv(win_cc) u32 = @ptrCast(@alignCast(obj.vtbl[2]));
        _ = fn_ptr(obj);
    }

    pub const DwMemBlob = struct {
        gpa: std.mem.Allocator,
        refs: std.atomic.Value(u32) = .init(1),
        stable_id: u64,
        backing: *ttf.SharedFontBytes,
        bytes: []const u8,

        pub fn createFromShared(gpa: std.mem.Allocator, backing: *ttf.SharedFontBytes) !*DwMemBlob {
            const node = try gpa.create(DwMemBlob);
            node.* = .{
                .gpa = gpa,
                .stable_id = types.nextStableFontId(),
                .backing = backing.retain(),
                .bytes = backing.bytes,
            };
            return node;
        }

        pub fn create(gpa: std.mem.Allocator, font_bytes: []const u8) !*DwMemBlob {
            const backing = try ttf.SharedFontBytes.createCopy(gpa, font_bytes);
            defer backing.release();
            return createFromShared(gpa, backing);
        }

        pub fn retain(self: *DwMemBlob) *DwMemBlob {
            _ = self.refs.fetchAdd(1, .monotonic);
            return self;
        }

        pub fn release(self: *DwMemBlob) void {
            if (self.refs.fetchSub(1, .acq_rel) == 1) {
                const gpa = self.gpa;
                const backing = self.backing;
                gpa.destroy(self);
                backing.release();
            }
        }
    };

    pub const DwMemStream = extern struct {
        vtbl: [*]const *const anyopaque = &stream_vtbl,
        refs: u32 = 1,
        blob: *DwMemBlob,

        const stream_vtbl = [_]*const anyopaque{
            @ptrCast(&queryInterface),
            @ptrCast(&addRef),
            @ptrCast(&release),
            @ptrCast(&readFileFragment),
            @ptrCast(&releaseFileFragment),
            @ptrCast(&getFileSize),
            @ptrCast(&getLastWriteTime),
        };

        fn queryInterface(self: *DwMemStream, riid: *const GUID, ppv: *?*anyopaque) callconv(win_cc) i32 {
            if (riid.eql(IID_IUnknown) or riid.eql(IID_IDWriteFontFileStream)) {
                _ = addRef(self);
                ppv.* = self;
                return S_OK;
            }
            ppv.* = null;
            return E_NOINTERFACE;
        }

        fn addRef(self: *DwMemStream) callconv(win_cc) u32 {
            return @atomicRmw(u32, &self.refs, .Add, 1, .monotonic) + 1;
        }

        fn release(self: *DwMemStream) callconv(win_cc) u32 {
            const prev = @atomicRmw(u32, &self.refs, .Sub, 1, .acq_rel);
            if (prev == 1) {
                const b = self.blob;
                const gpa = b.gpa;
                gpa.destroy(self);
                b.release();
                return 0;
            }
            return prev - 1;
        }

        fn readFileFragment(
            self: *DwMemStream,
            fragment_start: *?*const anyopaque,
            offset: u64,
            fragment_size: u64,
            fragment_ctx: *?*anyopaque,
        ) callconv(win_cc) i32 {
            fragment_ctx.* = null;
            const total: u64 = self.blob.bytes.len;
            if (offset > total or fragment_size > total - offset) {
                fragment_start.* = null;
                return E_FAIL;
            }
            const off_usize: usize = @intCast(offset);
            fragment_start.* = if (fragment_size == 0) self.blob.bytes.ptr else self.blob.bytes[off_usize..].ptr;
            return S_OK;
        }

        fn releaseFileFragment(_: *DwMemStream, _: ?*anyopaque) callconv(win_cc) void {}

        fn getFileSize(self: *DwMemStream, out_size: *u64) callconv(win_cc) i32 {
            out_size.* = self.blob.bytes.len;
            return S_OK;
        }

        fn getLastWriteTime(_: *DwMemStream, out_time: *u64) callconv(win_cc) i32 {
            out_time.* = 0;
            return S_OK;
        }
    };

    // Key contract: `key` encodes a live `*DwMemBlob` address; `createMemoryFontFace` holds a ref
    // during `CreateFontFace`, and each spawned `DwMemStream` retains its own ref until `Release`.
    pub const DwMemLoader = extern struct {
        vtbl: [*]const *const anyopaque = &loader_vtbl,

        const loader_vtbl = [_]*const anyopaque{
            @ptrCast(&queryInterface),
            @ptrCast(&addRef),
            @ptrCast(&release),
            @ptrCast(&createStreamFromKey),
        };

        fn queryInterface(self: *DwMemLoader, riid: *const GUID, ppv: *?*anyopaque) callconv(win_cc) i32 {
            if (riid.eql(IID_IUnknown) or riid.eql(IID_IDWriteFontFileLoader)) {
                ppv.* = self;
                return S_OK;
            }
            ppv.* = null;
            return E_NOINTERFACE;
        }

        fn addRef(_: *DwMemLoader) callconv(win_cc) u32 {
            return 2;
        }

        fn release(_: *DwMemLoader) callconv(win_cc) u32 {
            return 1;
        }

        pub fn createStreamFromKey(
            _: *DwMemLoader,
            key: ?*const anyopaque,
            key_size: u32,
            out_stream: *?*anyopaque,
        ) callconv(win_cc) i32 {
            out_stream.* = null;
            if (key == null or key_size != @sizeOf(usize)) return E_INVALIDARG;
            const addr = @as(*align(1) const usize, @ptrCast(key.?)).*;
            if (addr == 0) return E_INVALIDARG;
            const blob: *DwMemBlob = @ptrFromInt(addr);
            const st = blob.gpa.create(DwMemStream) catch return E_OUTOFMEMORY;
            st.* = .{ .blob = blob.retain() };
            out_stream.* = st;
            return S_OK;
        }
    };

    var g_mem_loader: DwMemLoader = .{};
    var g_state: std.atomic.Value(u8) = .init(0);
    var g_factory: ?*ComObj = null;
    var g_factory2: ?*ComObj = null;
    var g_sys_coll: ?*ComObj = null;
    var g_loader_registered: bool = false;

    const DWriteCreateFactoryFn = *const fn (u32, *const GUID, *?*ComObj) callconv(win_cc) i32;

    fn ensureReady() bool {
        if (comptime !is_win_dwrite) return false;
        while (true) {
            switch (g_state.load(.acquire)) {
                2 => return true,
                3 => return false,
                0 => {
                    if (g_state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
                        const dll_name = std.unicode.utf8ToUtf16LeStringLiteral("dwrite.dll");
                        if (Win32Fs.LoadLibraryW(dll_name)) |hmod| {
                            if (Win32Fs.GetProcAddress(hmod, "DWriteCreateFactory")) |proc| {
                                const create_fn: DWriteCreateFactoryFn = @ptrCast(@alignCast(proc));
                                var fac: ?*ComObj = null;
                                if (create_fn(0, &IID_IDWriteFactory, &fac) >= 0 and fac != null) {
                                    g_factory = fac;
                                    const qi: *const fn (*ComObj, *const GUID, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.?.vtbl[0]));
                                    var fac2: ?*ComObj = null;
                                    if (qi(fac.?, &IID_IDWriteFactory2, &fac2) >= 0) g_factory2 = fac2;

                                    const get_sys: *const fn (*ComObj, *?*ComObj, i32) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.?.vtbl[3]));
                                    var coll: ?*ComObj = null;
                                    if (get_sys(fac.?, &coll, 0) >= 0) g_sys_coll = coll;

                                    const reg_loader: *const fn (*ComObj, *DwMemLoader) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.?.vtbl[13]));
                                    g_loader_registered = reg_loader(fac.?, &g_mem_loader) >= 0;

                                    g_state.store(2, .release);
                                    return true;
                                }
                            }
                        }
                        g_state.store(3, .release);
                        return false;
                    }
                },
                else => std.atomic.spinLoopHint(),
            }
        }
    }

    pub fn createMemoryFontFace(blob: *DwMemBlob, face_index: u32) ?*anyopaque {
        if (!ensureReady() or !g_loader_registered) return null;
        const fac = g_factory orelse return null;

        const key_addr: usize = @intFromPtr(blob);
        const create_ref: *const fn (*ComObj, *const anyopaque, u32, *DwMemLoader, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.vtbl[8]));
        var font_file: ?*ComObj = null;
        if (create_ref(fac, &key_addr, @sizeOf(usize), &g_mem_loader, &font_file) < 0 or font_file == null) return null;
        defer comRelease(font_file);

        const analyze: *const fn (*ComObj, *i32, *u32, *u32, *u32) callconv(win_cc) i32 = @ptrCast(@alignCast(font_file.?.vtbl[5]));
        var supported: i32 = 0;
        var file_type: u32 = 0;
        var face_type: u32 = 0;
        var num_faces: u32 = 0;
        if (analyze(font_file.?, &supported, &file_type, &face_type, &num_faces) < 0 or supported == 0 or face_index >= num_faces) return null;

        const create_face: *const fn (*ComObj, u32, u32, *const *ComObj, u32, u32, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.vtbl[9]));
        const ff_ptr = font_file.?;
        var face: ?*ComObj = null;
        if (create_face(fac, face_type, 1, &ff_ptr, face_index, DWRITE_FONT_SIMULATIONS_NONE, &face) < 0 or face == null) return null;
        return @ptrCast(face.?);
    }

    fn mapCssFamily(family: []const u8) []const u8 {
        if (family.len == 0 or std.ascii.eqlIgnoreCase(family, "sans-serif") or std.ascii.eqlIgnoreCase(family, "system-ui") or std.ascii.eqlIgnoreCase(family, "ui-sans-serif")) {
            return "Segoe UI";
        }
        if (std.ascii.eqlIgnoreCase(family, "monospace") or std.ascii.eqlIgnoreCase(family, "ui-monospace")) {
            return "Consolas";
        }
        if (std.ascii.eqlIgnoreCase(family, "serif") or std.ascii.eqlIgnoreCase(family, "ui-serif")) {
            return "Times New Roman";
        }
        return family;
    }

    fn findSystemFont(family_utf8: []const u8, weight: u32, italic: bool) ?*ComObj {
        const coll = g_sys_coll orelse return null;
        var wname: [128]u16 = undefined;
        const wlen = std.unicode.utf8ToUtf16Le(&wname, family_utf8) catch return null;
        if (wlen >= wname.len) return null;
        wname[wlen] = 0;

        const find_fn: *const fn (*ComObj, [*:0]const u16, *u32, *i32) callconv(win_cc) i32 = @ptrCast(@alignCast(coll.vtbl[5]));
        var idx: u32 = 0;
        var exists: i32 = 0;
        if (find_fn(coll, wname[0..wlen :0].ptr, &idx, &exists) < 0 or exists == 0) return null;

        const get_fam: *const fn (*ComObj, u32, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(coll.vtbl[4]));
        var fam: ?*ComObj = null;
        if (get_fam(coll, idx, &fam) < 0 or fam == null) return null;
        defer comRelease(fam);

        const get_match: *const fn (*ComObj, u32, u32, u32, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fam.?.vtbl[7]));
        var font: ?*ComObj = null;
        const dw_style: u32 = if (italic) DWRITE_FONT_STYLE_ITALIC else DWRITE_FONT_STYLE_NORMAL;
        if (get_match(fam.?, weight, DWRITE_FONT_STRETCH_NORMAL, dw_style, &font) < 0 or font == null) return null;
        return font;
    }

    fn fontCreateFace(font: *ComObj) ?*ComObj {
        const fn_ptr: *const fn (*ComObj, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(font.vtbl[13]));
        var face: ?*ComObj = null;
        if (fn_ptr(font, &face) < 0) return null;
        return face;
    }

    fn fontHasChar(font: *ComObj, cp: u32) bool {
        const fn_ptr: *const fn (*ComObj, u32, *i32) callconv(win_cc) i32 = @ptrCast(@alignCast(font.vtbl[12]));
        var exists: i32 = 0;
        return fn_ptr(font, cp, &exists) >= 0 and exists != 0;
    }

    pub fn faceGetMetrics(face: *ComObj) DWRITE_FONT_METRICS {
        const fn_ptr: *const fn (*ComObj, *DWRITE_FONT_METRICS) callconv(win_cc) void = @ptrCast(@alignCast(face.vtbl[8]));
        var fm: DWRITE_FONT_METRICS = .{};
        fn_ptr(face, &fm);
        return fm;
    }

    pub fn faceGlyphIndex(face: *ComObj, cp: u32) u16 {
        const fn_ptr: *const fn (*ComObj, *const u32, u32, *u16) callconv(win_cc) i32 = @ptrCast(@alignCast(face.vtbl[11]));
        var gid: u16 = 0;
        if (fn_ptr(face, &cp, 1, &gid) < 0) return 0;
        return gid;
    }

    fn faceGlyphAdvance(face: *ComObj, gid: u16, em_size: f32, upm: u16) f32 {
        const fn_ptr: *const fn (*ComObj, *const u16, u32, *DWRITE_GLYPH_METRICS, i32) callconv(win_cc) i32 = @ptrCast(@alignCast(face.vtbl[10]));
        var gm: DWRITE_GLYPH_METRICS = .{};
        if (fn_ptr(face, &gid, 1, &gm, 0) < 0) return em_size * 0.55;
        return @as(f32, @floatFromInt(gm.advanceWidth)) * em_size / @max(@as(f32, @floatFromInt(upm)), 1.0);
    }

    pub fn tryGetFontTable(
        raw_face: *anyopaque,
        open_type_tag_be: u32,
    ) ?struct { ptr: [*]const u8, len: u32, ctx: ?*anyopaque } {
        if (comptime !is_win_dwrite) return null;
        const face: *ComObj = @ptrCast(@alignCast(raw_face));
        // DirectWrite `DWRITE_MAKE_OPENTYPE_TAG` expects little-endian tag order; HarfBuzz passes BE.
        const le_tag = @byteSwap(open_type_tag_be);
        const try_fn: *const fn (*ComObj, u32, *?*const anyopaque, *u32, *?*anyopaque, *i32) callconv(win_cc) i32 = @ptrCast(@alignCast(face.vtbl[12]));
        var data_ptr: ?*const anyopaque = null;
        var data_len: u32 = 0;
        var table_ctx: ?*anyopaque = null;
        var exists: i32 = 0;
        if (try_fn(face, le_tag, &data_ptr, &data_len, &table_ctx, &exists) < 0 or exists == 0 or data_ptr == null or data_len == 0) {
            if (table_ctx != null) releaseFontTable(raw_face, table_ctx);
            return null;
        }
        return .{
            .ptr = @ptrCast(data_ptr.?),
            .len = data_len,
            .ctx = table_ctx,
        };
    }

    pub fn releaseFontTable(raw_face: *anyopaque, table_ctx: ?*anyopaque) void {
        if (comptime !is_win_dwrite) return;
        if (table_ctx == null) return;
        const face: *ComObj = @ptrCast(@alignCast(raw_face));
        const rel_fn: *const fn (*ComObj, ?*anyopaque) callconv(win_cc) void = @ptrCast(@alignCast(face.vtbl[13]));
        rel_fn(face, table_ctx);
    }

    pub fn faceHasColorTables(raw_face: *anyopaque) bool {
        if (comptime !is_win_dwrite) return false;
        inline for ([_]u32{ 0x434F4C52, 0x43424454, 0x73626978 }) |tag_be| {
            if (tryGetFontTable(raw_face, tag_be)) |tbl| {
                releaseFontTable(raw_face, tbl.ctx);
                return true;
            }
        }
        return false;
    }

    pub fn computeFaceHash(raw_face: *anyopaque, mem_blob: ?*DwMemBlob, variations: []const ir.FontVariation) u64 {
        const face: *ComObj = @ptrCast(@alignCast(raw_face));
        const get_idx: *const fn (*ComObj) callconv(win_cc) u32 = @ptrCast(@alignCast(face.vtbl[5]));
        const get_sims: *const fn (*ComObj) callconv(win_cc) u32 = @ptrCast(@alignCast(face.vtbl[6]));
        const face_idx = get_idx(face);
        const sims = get_sims(face);

        var base_h: u64 = 0;
        if (mem_blob) |mb| {
            base_h = types.computeFontHash(mb.stable_id, face_idx, variations);
        } else {
            const get_files: *const fn (*ComObj, *u32, ?[*]?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(face.vtbl[4]));
            var file_count: u32 = 1;
            var files: [1]?*ComObj = .{null};
            var base_id: u64 = 0;
            if (get_files(face, &file_count, &files) >= 0 and files[0] != null) {
                defer comRelease(files[0]);
                const fobj = files[0].?;
                const get_ref_key: *const fn (*ComObj, *?*const anyopaque, *u32) callconv(win_cc) i32 = @ptrCast(@alignCast(fobj.vtbl[3]));
                var ref_ptr: ?*const anyopaque = null;
                var ref_sz: u32 = 0;
                if (get_ref_key(fobj, &ref_ptr, &ref_sz) >= 0 and ref_ptr != null and ref_sz > 0 and ref_sz != @sizeOf(usize)) {
                    const key_bytes = @as([*]const u8, @ptrCast(ref_ptr.?))[0..ref_sz];
                    base_id = std.hash.Wyhash.hash(0x4457_4649_4C45, key_bytes) | 1;
                }
            }
            if (base_id == 0) {
                var fb_hasher = std.hash.Wyhash.init(0x4457_4845_4144);
                var saw_table = false;
                if (tryGetFontTable(raw_face, 0x68656164)) |head_tbl| {
                    defer releaseFontTable(raw_face, head_tbl.ctx);
                    fb_hasher.update(head_tbl.ptr[0..@min(head_tbl.len, 64)]);
                    saw_table = true;
                }
                if (tryGetFontTable(raw_face, 0x6E616D65)) |name_tbl| {
                    defer releaseFontTable(raw_face, name_tbl.ctx);
                    fb_hasher.update(name_tbl.ptr[0..@min(name_tbl.len, 512)]);
                    saw_table = true;
                }
                if (tryGetFontTable(raw_face, 0x6D617870)) |maxp_tbl| {
                    defer releaseFontTable(raw_face, maxp_tbl.ctx);
                    fb_hasher.update(maxp_tbl.ptr[0..@min(maxp_tbl.len, 32)]);
                    saw_table = true;
                }
                base_id = if (saw_table) (fb_hasher.final() | 1) else types.nextStableFontId();
            }
            base_h = types.computeFontHash(base_id, face_idx, variations);
        }
        return if (sims != 0) (std.hash.Wyhash.hash(base_h, std.mem.asBytes(&sims)) | 1) else base_h;
    }

    pub fn createPrimaryFontFace(
        mem_dw_face: ?*anyopaque,
        family: []const u8,
        weight: ir.FontWeight,
        italic: bool,
    ) ?struct { face: *ComObj, from_mem: bool } {
        if (!ensureReady()) return null;
        if (mem_dw_face) |df| {
            comAddRef(df);
            return .{ .face = @ptrCast(@alignCast(df)), .from_mem = true };
        }
        const mapped = mapCssFamily(family);
        const w: u32 = @backingInt(weight);
        const sys_font = findSystemFont(mapped, w, italic) orelse
            findSystemFont("Segoe UI", w, italic) orelse
            findSystemFont("Arial", w, italic) orelse return null;
        defer comRelease(sys_font);
        const face = fontCreateFace(sys_font) orelse return null;
        return .{ .face = face, .from_mem = false };
    }

    pub fn createVariedFontFace(
        base_face: *ComObj,
        mem_blob: ?*DwMemBlob,
        variations: []const ir.FontVariation,
    ) struct {
        face: *ComObj,
        variations_applied: bool,
        font_hash: u64,
        norm_vars: [32]ir.FontVariation = undefined,
        norm_count: usize = 0,
    } {
        if (variations.len > 0) blk: {
            const qi: *const fn (*ComObj, *const GUID, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(base_face.vtbl[0]));
            var ff5_raw: ?*ComObj = null;
            if (qi(base_face, &IID_IDWriteFontFace5, &ff5_raw) < 0 or ff5_raw == null) break :blk;
            defer comRelease(ff5_raw);
            const ff5 = ff5_raw.?;

            const has_var_fn: *const fn (*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(ff5.vtbl[55]));
            if (has_var_fn(ff5) == 0) break :blk;

            const get_res_fn: *const fn (*ComObj, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(ff5.vtbl[56]));
            var res_raw: ?*ComObj = null;
            if (get_res_fn(ff5, &res_raw) < 0 or res_raw == null) break :blk;
            defer comRelease(res_raw);
            const res = res_raw.?;

            const get_axis_cnt: *const fn (*ComObj) callconv(win_cc) u32 = @ptrCast(@alignCast(res.vtbl[5]));
            const axis_cnt = get_axis_cnt(res);
            if (axis_cnt == 0 or axis_cnt > 32) break :blk;

            var axis_vals: [32]DWRITE_FONT_AXIS_VALUE = undefined;
            var axis_ranges: [32]DWRITE_FONT_AXIS_RANGE = undefined;
            const get_def: *const fn (*ComObj, [*]DWRITE_FONT_AXIS_VALUE, u32) callconv(win_cc) i32 = @ptrCast(@alignCast(res.vtbl[6]));
            const get_rng: *const fn (*ComObj, [*]DWRITE_FONT_AXIS_RANGE, u32) callconv(win_cc) i32 = @ptrCast(@alignCast(res.vtbl[7]));
            if (get_def(res, &axis_vals, axis_cnt) < 0 or get_rng(res, &axis_ranges, axis_cnt) < 0) break :blk;

            var any_matched = false;
            var matched_wght = false;
            var matched_italic = false;
            for (0..axis_cnt) |ai| {
                for (variations) |v| {
                    const dw_tag: u32 = @bitCast(v.tag);
                    if (axis_vals[ai].axisTag == dw_tag) {
                        axis_vals[ai].value = std.math.clamp(v.value, axis_ranges[ai].minValue, @max(axis_ranges[ai].minValue, axis_ranges[ai].maxValue));
                        any_matched = true;
                        if (std.mem.eql(u8, &v.tag, "wght")) matched_wght = true;
                        if (std.mem.eql(u8, &v.tag, "ital") or std.mem.eql(u8, &v.tag, "slnt")) matched_italic = true;
                    }
                }
            }
            if (!any_matched) break :blk;

            const get_sims: *const fn (*ComObj) callconv(win_cc) u32 = @ptrCast(@alignCast(base_face.vtbl[6]));
            var new_sims = get_sims(base_face);
            if (matched_wght) new_sims &= ~DWRITE_FONT_SIMULATIONS_BOLD;
            if (matched_italic) new_sims &= ~DWRITE_FONT_SIMULATIONS_OBLIQUE;

            const create_ff: *const fn (*ComObj, u32, [*]const DWRITE_FONT_AXIS_VALUE, u32, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(res.vtbl[13]));
            var new_ff5: ?*ComObj = null;
            if (create_ff(res, new_sims, &axis_vals, axis_cnt, &new_ff5) >= 0 and new_ff5 != null) {
                var norm_vars: [32]ir.FontVariation = undefined;
                for (0..axis_cnt) |ai| {
                    norm_vars[ai] = .{ .tag = @bitCast(axis_vals[ai].axisTag), .value = axis_vals[ai].value };
                }
                const fhash = computeFaceHash(@ptrCast(new_ff5.?), mem_blob, norm_vars[0..axis_cnt]);
                return .{
                    .face = new_ff5.?,
                    .variations_applied = true,
                    .font_hash = fhash,
                    .norm_vars = norm_vars,
                    .norm_count = axis_cnt,
                };
            }
        }
        comAddRef(base_face);
        return .{
            .face = base_face,
            .variations_applied = false,
            .font_hash = computeFaceHash(@ptrCast(base_face), mem_blob, &.{}),
        };
    }

    const DwClusterAnalysisSource = extern struct {
        vtbl: [*]const *const anyopaque = &source_vtbl,
        text_u16: [*]const u16,
        text_len: u32,
        locale_z: [*:0]const u16,

        const source_vtbl = [_]*const anyopaque{
            @ptrCast(&queryInterface),
            @ptrCast(&addRef),
            @ptrCast(&release),
            @ptrCast(&getTextAtPosition),
            @ptrCast(&getTextBeforePosition),
            @ptrCast(&getParagraphReadingDirection),
            @ptrCast(&getLocaleName),
            @ptrCast(&getNumberSubstitution),
        };

        fn queryInterface(self: *DwClusterAnalysisSource, riid: *const GUID, ppv: *?*anyopaque) callconv(win_cc) i32 {
            if (riid.eql(IID_IUnknown) or riid.eql(IID_IDWriteTextAnalysisSource)) {
                ppv.* = self;
                return S_OK;
            }
            ppv.* = null;
            return E_NOINTERFACE;
        }
        fn addRef(_: *DwClusterAnalysisSource) callconv(win_cc) u32 {
            return 2;
        }
        fn release(_: *DwClusterAnalysisSource) callconv(win_cc) u32 {
            return 1;
        }
        fn getTextAtPosition(self: *DwClusterAnalysisSource, pos: u32, out_text: *[*]const u16, out_len: *u32) callconv(win_cc) i32 {
            if (pos >= self.text_len) {
                out_text.* = self.text_u16 + self.text_len;
                out_len.* = 0;
            } else {
                out_text.* = self.text_u16 + pos;
                out_len.* = self.text_len - pos;
            }
            return S_OK;
        }
        fn getTextBeforePosition(self: *DwClusterAnalysisSource, pos: u32, out_text: *[*]const u16, out_len: *u32) callconv(win_cc) i32 {
            out_text.* = self.text_u16;
            out_len.* = @min(pos, self.text_len);
            return S_OK;
        }
        fn getParagraphReadingDirection(_: *DwClusterAnalysisSource) callconv(win_cc) u32 {
            return 0;
        }
        fn getLocaleName(self: *DwClusterAnalysisSource, pos: u32, out_len: *u32, out_locale: *[*:0]const u16) callconv(win_cc) i32 {
            out_len.* = if (pos < self.text_len) self.text_len - pos else 0;
            out_locale.* = self.locale_z;
            return S_OK;
        }
        fn getNumberSubstitution(self: *DwClusterAnalysisSource, pos: u32, out_len: *u32, out_sub: *?*anyopaque) callconv(win_cc) i32 {
            out_len.* = if (pos < self.text_len) self.text_len - pos else 0;
            out_sub.* = null;
            return S_OK;
        }
    };

    pub fn mapFallbackCluster(
        family: []const u8,
        weight: ir.FontWeight,
        italic: bool,
        locale: []const u8,
        cluster_utf8: []const u8,
        prefer_emoji: bool,
    ) ?*ComObj {
        if (!ensureReady()) return null;
        const w: u32 = @backingInt(weight);
        const first_cp: u21 = if (cluster_utf8.len > 0)
            (std.unicode.utf8Decode(cluster_utf8[0..@min(cluster_utf8.len, std.unicode.utf8ByteSequenceLength(cluster_utf8[0]) catch 1)]) catch ' ')
        else
            ' ';

        if (prefer_emoji) {
            if (findSystemFont("Segoe UI Emoji", w, false)) |ef| {
                defer comRelease(ef);
                if (fontHasChar(ef, first_cp)) {
                    if (fontCreateFace(ef)) |face| return face;
                }
            }
        }

        if (g_factory2) |fac2| {
            const get_fb: *const fn (*ComObj, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fac2.vtbl[26]));
            var fb: ?*ComObj = null;
            if (get_fb(fac2, &fb) >= 0 and fb != null) {
                defer comRelease(fb);
                var u16_buf: [64]u16 = undefined;
                if (std.unicode.utf8ToUtf16Le(&u16_buf, cluster_utf8)) |u16_len| {
                    if (u16_len > 0) {
                        var loc_buf: [64]u16 = undefined;
                        const loc_len = if (locale.len > 0)
                            (std.unicode.utf8ToUtf16Le(&loc_buf, locale) catch 0)
                        else
                            0;
                        loc_buf[@min(loc_len, loc_buf.len - 1)] = 0;

                        var fam_buf: [128]u16 = undefined;
                        const mapped_fam = mapCssFamily(family);
                        const fam_len = std.unicode.utf8ToUtf16Le(&fam_buf, mapped_fam) catch 0;
                        fam_buf[@min(fam_len, fam_buf.len - 1)] = 0;

                        var src = DwClusterAnalysisSource{
                            .text_u16 = &u16_buf,
                            .text_len = @intCast(u16_len),
                            .locale_z = loc_buf[0..@min(loc_len, loc_buf.len - 1) :0].ptr,
                        };
                        const map_chars: *const fn (
                            *ComObj,
                            *DwClusterAnalysisSource,
                            u32,
                            u32,
                            ?*ComObj,
                            ?[*:0]const u16,
                            u32,
                            u32,
                            u32,
                            *u32,
                            *?*ComObj,
                            *f32,
                        ) callconv(win_cc) i32 = @ptrCast(@alignCast(fb.?.vtbl[3]));
                        var mapped_len: u32 = 0;
                        var mapped_font: ?*ComObj = null;
                        var scale: f32 = 1.0;
                        const dw_style: u32 = if (italic) DWRITE_FONT_STYLE_ITALIC else DWRITE_FONT_STYLE_NORMAL;
                        if (map_chars(
                            fb.?,
                            &src,
                            0,
                            @intCast(u16_len),
                            g_sys_coll,
                            if (fam_len > 0) fam_buf[0..fam_len :0].ptr else null,
                            w,
                            dw_style,
                            DWRITE_FONT_STRETCH_NORMAL,
                            &mapped_len,
                            &mapped_font,
                            &scale,
                        ) >= 0 and mapped_font != null) {
                            defer comRelease(mapped_font);
                            if (fontCreateFace(mapped_font.?)) |face| {
                                if (faceGlyphIndex(face, first_cp) != 0) return face;
                                comRelease(face);
                            }
                        }
                    }
                } else |_| {}
            }
        }

        const fallback_families = [_][]const u8{
            "Segoe UI Emoji",
            "Microsoft YaHei",
            "Yu Gothic UI",
            "Malgun Gothic",
            "Segoe UI Symbol",
            "SimSun",
            "Segoe UI",
        };
        for (fallback_families) |fb_name| {
            if (findSystemFont(fb_name, w, italic)) |fb_font| {
                defer comRelease(fb_font);
                if (fontHasChar(fb_font, first_cp)) {
                    if (fontCreateFace(fb_font)) |fb_face| return fb_face;
                }
            }
        }
        return null;
    }

    pub fn faceMetricsAndDecorations(face: *ComObj, safe_size: f32, line_mult: f32) struct {
        ascent: f32,
        descent: f32,
        line_height: f32,
        dec: types.FontDecorationMetrics,
    } {
        const fm = faceGetMetrics(face);
        const upm = @max(@as(f32, @floatFromInt(fm.designUnitsPerEm)), 1.0);
        const asc = @max(1.0, @as(f32, @floatFromInt(fm.ascent)) * safe_size / upm);
        const desc = @max(0.0, @as(f32, @floatFromInt(fm.descent)) * safe_size / upm);
        const lead = @max(0.0, @as(f32, @floatFromInt(fm.lineGap)) * safe_size / upm);
        const lh = @ceil(@max(@max(safe_size, asc + desc + lead), safe_size * line_mult));
        var dec = types.defaultDecorationMetrics(safe_size, asc);
        if (fm.underlineThickness > 0) {
            dec.underline_thickness = @max(0.5, @as(f32, @floatFromInt(fm.underlineThickness)) * safe_size / upm);
            if (fm.underlinePosition < 0) {
                dec.underline_offset = @max(0.5, (-@as(f32, @floatFromInt(fm.underlinePosition)) * safe_size / upm));
            }
        }
        if (fm.strikethroughThickness > 0) {
            dec.strikeout_thickness = @max(0.5, @as(f32, @floatFromInt(fm.strikethroughThickness)) * safe_size / upm);
            if (fm.strikethroughPosition > 0) {
                dec.strikeout_offset = @max(0.5, @as(f32, @floatFromInt(fm.strikethroughPosition)) * safe_size / upm);
            }
        }
        return .{ .ascent = asc, .descent = desc, .line_height = lh, .dec = dec };
    }

    pub fn shapeSegment(
        gpa: std.mem.Allocator,
        mem_dw_face: ?*anyopaque,
        mem_dw_blob: ?*DwMemBlob,
        st: ir.TextStyle,
        safe_size: f32,
        line_mult: f32,
        full_text: []const u8,
        seg_start: u32,
        seg_end: u32,
        dw_faces: *std.ArrayListUnmanaged(*anyopaque),
        dw_blobs: *std.ArrayListUnmanaged(*DwMemBlob),
        atoms: *std.ArrayListUnmanaged(types.ShapedAtom),
    ) !bool {
        if (!ensureReady()) return false;
        const weight: u32 = @backingInt(st.weight);
        const italic = st.style == .italic;

        var primary_face: ?*ComObj = null;
        var primary_from_mem = false;
        if (mem_dw_face) |df| {
            comAddRef(df);
            primary_face = @ptrCast(@alignCast(df));
            primary_from_mem = true;
        }
        if (primary_face == null) {
            const mapped = mapCssFamily(st.family);
            const sys_font = findSystemFont(mapped, weight, italic) orelse
                findSystemFont("Segoe UI", weight, italic) orelse
                findSystemFont("Arial", weight, italic) orelse return false;
            defer comRelease(sys_font);
            primary_face = fontCreateFace(sys_font) orelse return false;
        }
        defer comRelease(primary_face);

        const p_fm = faceGetMetrics(primary_face.?);
        const p_upm = @max(@as(f32, @floatFromInt(p_fm.designUnitsPerEm)), 1.0);
        const asc = @max(1.0, @as(f32, @floatFromInt(p_fm.ascent)) * safe_size / p_upm);
        const desc = @max(0.0, @as(f32, @floatFromInt(p_fm.descent)) * safe_size / p_upm);
        const lead = @max(0.0, @as(f32, @floatFromInt(p_fm.lineGap)) * safe_size / p_upm);
        const lh = @ceil(@max(@max(safe_size, asc + desc + lead), safe_size * line_mult));
        var p_dec = types.defaultDecorationMetrics(safe_size, asc);
        if (p_fm.underlineThickness > 0) {
            p_dec.underline_thickness = @max(0.5, @as(f32, @floatFromInt(p_fm.underlineThickness)) * safe_size / p_upm);
            if (p_fm.underlinePosition < 0) {
                p_dec.underline_offset = @max(0.5, (-@as(f32, @floatFromInt(p_fm.underlinePosition)) * safe_size / p_upm));
            }
        }
        if (p_fm.strikethroughThickness > 0) {
            p_dec.strikeout_thickness = @max(0.5, @as(f32, @floatFromInt(p_fm.strikethroughThickness)) * safe_size / p_upm);
            if (p_fm.strikethroughPosition > 0) {
                p_dec.strikeout_offset = @max(0.5, @as(f32, @floatFromInt(p_fm.strikethroughPosition)) * safe_size / p_upm);
            }
        }

        const fallback_families = [_][]const u8{
            "Segoe UI Emoji",
            "Microsoft YaHei",
            "Yu Gothic UI",
            "Malgun Gothic",
            "Segoe UI Symbol",
            "SimSun",
            "Segoe UI",
        };

        const slice = full_text[seg_start..seg_end];
        var i: usize = 0;
        var prev_was_space = false;
        var first_cp = true;

        while (i < slice.len) {
            const seq = std.unicode.utf8ByteSequenceLength(slice[i]) catch 1;
            const next_i = @min(i + seq, slice.len);
            const cp = std.unicode.utf8Decode(slice[i..next_i]) catch 0xFFFD;
            const is_sp = (cp == ' ' or cp == '\t');
            const can_brk = (!first_cp) and (prev_was_space or types.isCjkBreakable(cp));
            prev_was_space = is_sp;
            first_cp = false;

            var chosen_face: *ComObj = primary_face.?;
            var chosen_owned = false;
            var used_mem = primary_from_mem;
            var chosen_upm = p_fm.designUnitsPerEm;
            var gid = faceGlyphIndex(chosen_face, cp);

            if (gid == 0 and !is_sp) {
                for (fallback_families) |fb_name| {
                    if (findSystemFont(fb_name, weight, italic)) |fb_font| {
                        defer comRelease(fb_font);
                        if (fontHasChar(fb_font, cp)) {
                            if (fontCreateFace(fb_font)) |fb_face| {
                                const fb_gid = faceGlyphIndex(fb_face, cp);
                                if (fb_gid != 0) {
                                    chosen_face = fb_face;
                                    chosen_owned = true;
                                    used_mem = false;
                                    chosen_upm = faceGetMetrics(fb_face).designUnitsPerEm;
                                    gid = fb_gid;
                                    break;
                                }
                                comRelease(fb_face);
                            }
                        }
                    }
                }
            }
            errdefer if (chosen_owned) comRelease(chosen_face);

            if (!chosen_owned) comAddRef(chosen_face);
            try retainUniqueDwFaceLocal(dw_faces, gpa, @ptrCast(chosen_face));
            if (used_mem) {
                if (mem_dw_blob) |db| try retainUniqueDwBlobLocal(dw_blobs, gpa, db);
            }

            const base_adv = if (gid != 0 or is_sp)
                faceGlyphAdvance(chosen_face, gid, safe_size, chosen_upm)
            else
                safe_size * (if (types.isCjkBreakable(cp)) @as(f32, 1.0) else @as(f32, 0.55));
            const adv = if (cp == '\t') base_adv * 4.0 else base_adv;

            try atoms.append(gpa, .{
                .source = if (gid != 0)
                    .{ .dw_face = .{ .ptr = @ptrCast(chosen_face), .font_hash = computeFaceHash(@ptrCast(chosen_face), if (used_mem) mem_dw_blob else null, &.{}) } }
                else if (is_sp)
                    .{ .fallback_cp = ' ' }
                else
                    .{ .fallback_cp = cp },
                .glyph_id = gid,
                .is_color = cp >= 0x1F000,
                .utf8_start = seg_start + @as(u32, @intCast(i)),
                .utf8_end = seg_start + @as(u32, @intCast(next_i)),
                .advance = @max(0.0, adv),
                .y_offset = 0,
                .ascent = asc,
                .descent = desc,
                .line_height = lh,
                .font_size = safe_size,
                .color = st.color,
                .text_align = st.text_align,
                .is_newline = false,
                .is_space = is_sp,
                .can_break_before = can_brk,
                .style_letter_spacing = st.letter_spacing,
                .style_word_spacing = st.word_spacing,
                .decoration = st.decoration,
                .decoration_style = st.decoration_style,
                .decoration_color = st.decoration_color orelse st.color,
                .decoration_thickness_mult = st.decoration_thickness_multiplier,
                .underline_offset = p_dec.underline_offset,
                .underline_thickness = p_dec.underline_thickness,
                .strikeout_offset = p_dec.strikeout_offset,
                .strikeout_thickness = p_dec.strikeout_thickness,
            });
            i = next_i;
        }
        return true;
    }

    pub const DwRasterBitmap = struct {
        rgba: []u8,
        bearing_x: i32,
        bearing_y: i32,
        width: u32,
        height: u32,
        is_color: bool,
    };

    const AlphaLayer = struct {
        alpha: []u8,
        bounds: RECT,
        color: DWRITE_COLOR_F,
        use_fg: bool,
    };

    fn analyzeRunAlpha(gpa: std.mem.Allocator, run: *const DWRITE_GLYPH_RUN, ox: f32, oy: f32) !?struct {
        alpha: []u8,
        bounds: RECT,
    } {
        if (g_factory2) |fac2| {
            const create_a2: *const fn (*ComObj, *const DWRITE_GLYPH_RUN, ?*const anyopaque, u32, u32, u32, u32, f32, f32, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fac2.vtbl[30]));
            var analysis: ?*ComObj = null;
            if (create_a2(
                fac2,
                run,
                null,
                DWRITE_RENDERING_MODE_NATURAL_SYMMETRIC,
                DWRITE_MEASURING_MODE_NATURAL,
                DWRITE_GRID_FIT_MODE_DEFAULT,
                DWRITE_TEXT_ANTIALIAS_MODE_GRAYSCALE,
                ox,
                oy,
                &analysis,
            ) >= 0 and analysis != null) {
                defer comRelease(analysis);
                const get_b: *const fn (*ComObj, u32, *RECT) callconv(win_cc) i32 = @ptrCast(@alignCast(analysis.?.vtbl[3]));
                var b: RECT = .{};
                if (get_b(analysis.?, DWRITE_TEXTURE_ALIASED_1x1, &b) >= 0 and b.right > b.left and b.bottom > b.top) {
                    const w: usize = @intCast(b.right - b.left);
                    const h: usize = @intCast(b.bottom - b.top);
                    if (w <= 2044 and h <= 2044) {
                        const buf = try gpa.alloc(u8, w * h);
                        errdefer gpa.free(buf);
                        const create_tex: *const fn (*ComObj, u32, *const RECT, [*]u8, u32) callconv(win_cc) i32 = @ptrCast(@alignCast(analysis.?.vtbl[4]));
                        if (create_tex(analysis.?, DWRITE_TEXTURE_ALIASED_1x1, &b, buf.ptr, @intCast(buf.len)) >= 0) {
                            return .{ .alpha = buf, .bounds = b };
                        }
                        gpa.free(buf);
                    }
                }
                return null;
            }
        }

        const fac = g_factory orelse return null;
        const create_a1: *const fn (*ComObj, *const DWRITE_GLYPH_RUN, f32, ?*const anyopaque, u32, u32, f32, f32, *?*ComObj) callconv(win_cc) i32 = @ptrCast(@alignCast(fac.vtbl[23]));
        var analysis: ?*ComObj = null;
        if (create_a1(
            fac,
            run,
            1.0,
            null,
            DWRITE_RENDERING_MODE_NATURAL_SYMMETRIC,
            DWRITE_MEASURING_MODE_NATURAL,
            ox,
            oy,
            &analysis,
        ) < 0 or analysis == null) return null;
        defer comRelease(analysis);

        const get_b: *const fn (*ComObj, u32, *RECT) callconv(win_cc) i32 = @ptrCast(@alignCast(analysis.?.vtbl[3]));
        var b: RECT = .{};
        if (get_b(analysis.?, DWRITE_TEXTURE_CLEARTYPE_3x1, &b) < 0 or b.right <= b.left or b.bottom <= b.top) return null;
        const w: usize = @intCast(b.right - b.left);
        const h: usize = @intCast(b.bottom - b.top);
        if (w > 2044 or h > 2044) return null;

        const rgb = try gpa.alloc(u8, w * h * 3);
        defer gpa.free(rgb);
        const create_tex: *const fn (*ComObj, u32, *const RECT, [*]u8, u32) callconv(win_cc) i32 = @ptrCast(@alignCast(analysis.?.vtbl[4]));
        if (create_tex(analysis.?, DWRITE_TEXTURE_CLEARTYPE_3x1, &b, rgb.ptr, @intCast(rgb.len)) < 0) return null;

        const alpha = try gpa.alloc(u8, w * h);
        for (0..w * h) |px| {
            const sum = @as(u32, rgb[px * 3 + 0]) + @as(u32, rgb[px * 3 + 1]) + @as(u32, rgb[px * 3 + 2]);
            alpha[px] = @intCast((sum + 1) / 3);
        }
        return .{ .alpha = alpha, .bounds = b };
    }

    pub fn rasterizeGlyph(
        gpa: std.mem.Allocator,
        raw_face: *anyopaque,
        glyph_id: u16,
        em_size: f32,
        raster_scale: f32,
    ) !?DwRasterBitmap {
        if (!ensureReady()) return null;
        if (glyph_id == 0 or !std.math.isFinite(em_size) or !std.math.isFinite(raster_scale)) return null;
        const px_em = em_size * raster_scale;
        if (px_em <= 0.5 or px_em > 2044.0) return null;

        const face: *ComObj = @ptrCast(@alignCast(raw_face));
        const gid_arr = [1]u16{glyph_id};
        const adv_arr = [1]f32{0.0};
        const off_arr = [1]DWRITE_GLYPH_OFFSET{.{}};
        const base_run = DWRITE_GLYPH_RUN{
            .fontFace = face,
            .fontEmSize = px_em,
            .glyphCount = 1,
            .glyphIndices = &gid_arr,
            .glyphAdvances = &adv_arr,
            .glyphOffsets = &off_arr,
        };

        // Try COLR/CPAL multi-layer color glyph translation first (Windows 8.1 / 10 / 11 Emoji).
        if (g_factory2) |fac2| {
            const translate_fn: *const fn (
                *ComObj,
                f32,
                f32,
                *const DWRITE_GLYPH_RUN,
                ?*const anyopaque,
                u32,
                ?*const anyopaque,
                u32,
                *?*ComObj,
            ) callconv(win_cc) i32 = @ptrCast(@alignCast(fac2.vtbl[28]));
            var enumerator: ?*ComObj = null;
            if (translate_fn(fac2, 0.0, 0.0, &base_run, null, DWRITE_MEASURING_MODE_NATURAL, null, 0, &enumerator) >= 0 and enumerator != null) {
                defer comRelease(enumerator);
                const move_next: *const fn (*ComObj, *i32) callconv(win_cc) i32 = @ptrCast(@alignCast(enumerator.?.vtbl[3]));
                const get_cur: *const fn (*ComObj, *?*const DWRITE_COLOR_GLYPH_RUN) callconv(win_cc) i32 = @ptrCast(@alignCast(enumerator.?.vtbl[4]));

                var layers: std.ArrayListUnmanaged(AlphaLayer) = .empty;
                defer {
                    for (layers.items) |ly| gpa.free(ly.alpha);
                    layers.deinit(gpa);
                }

                var min_l: i32 = std.math.maxInt(i32);
                var min_t: i32 = std.math.maxInt(i32);
                var max_r: i32 = std.math.minInt(i32);
                var max_b: i32 = std.math.minInt(i32);

                while (true) {
                    var has_run: i32 = 0;
                    if (move_next(enumerator.?, &has_run) < 0 or has_run == 0) break;
                    var crun: ?*const DWRITE_COLOR_GLYPH_RUN = null;
                    if (get_cur(enumerator.?, &crun) < 0 or crun == null) break;
                    var sub_run = crun.?.glyphRun;
                    sub_run.fontEmSize = crun.?.glyphRun.fontEmSize;
                    if (try analyzeRunAlpha(gpa, &sub_run, crun.?.baselineOriginX, crun.?.baselineOriginY)) |res| {
                        min_l = @min(min_l, res.bounds.left);
                        min_t = @min(min_t, res.bounds.top);
                        max_r = @max(max_r, res.bounds.right);
                        max_b = @max(max_b, res.bounds.bottom);
                        layers.append(gpa, .{
                            .alpha = res.alpha,
                            .bounds = res.bounds,
                            .color = crun.?.runColor,
                            .use_fg = crun.?.paletteIndex == 0xFFFF,
                        }) catch {
                            gpa.free(res.alpha);
                            return error.OutOfMemory;
                        };
                    }
                }

                if (layers.items.len > 0 and max_r > min_l and max_b > min_t) {
                    const uw: u32 = @intCast(max_r - min_l);
                    const uh: u32 = @intCast(max_b - min_t);
                    if (uw <= 2044 and uh <= 2044) {
                        const out = try gpa.alloc(u8, @as(usize, uw) * @as(usize, uh) * 4);
                        @memset(out, 0);
                        for (layers.items) |ly| {
                            const lw: usize = @intCast(ly.bounds.right - ly.bounds.left);
                            const lh: usize = @intCast(ly.bounds.bottom - ly.bounds.top);
                            const cr: f32 = if (ly.use_fg) 1.0 else std.math.clamp(ly.color.r, 0.0, 1.0);
                            const cg: f32 = if (ly.use_fg) 1.0 else std.math.clamp(ly.color.g, 0.0, 1.0);
                            const cb: f32 = if (ly.use_fg) 1.0 else std.math.clamp(ly.color.b, 0.0, 1.0);
                            const ca: f32 = if (ly.use_fg) 1.0 else std.math.clamp(ly.color.a, 0.0, 1.0);

                            for (0..lh) |ry| {
                                const dy: usize = @intCast(ly.bounds.top - min_t + @as(i32, @intCast(ry)));
                                for (0..lw) |rx| {
                                    const cov = @as(f32, @floatFromInt(ly.alpha[ry * lw + rx])) / 255.0;
                                    const sa = ca * cov;
                                    if (sa <= 0.001) continue;
                                    const dx: usize = @intCast(ly.bounds.left - min_l + @as(i32, @intCast(rx)));
                                    const off = (dy * @as(usize, uw) + dx) * 4;
                                    const dr = @as(f32, @floatFromInt(out[off + 0])) / 255.0;
                                    const dg = @as(f32, @floatFromInt(out[off + 1])) / 255.0;
                                    const db = @as(f32, @floatFromInt(out[off + 2])) / 255.0;
                                    const da = @as(f32, @floatFromInt(out[off + 3])) / 255.0;
                                    const inv = 1.0 - sa;
                                    out[off + 0] = @intFromFloat(@round(std.math.clamp(cr * sa + dr * inv, 0.0, 1.0) * 255.0));
                                    out[off + 1] = @intFromFloat(@round(std.math.clamp(cg * sa + dg * inv, 0.0, 1.0) * 255.0));
                                    out[off + 2] = @intFromFloat(@round(std.math.clamp(cb * sa + db * inv, 0.0, 1.0) * 255.0));
                                    out[off + 3] = @intFromFloat(@round(std.math.clamp(sa + da * inv, 0.0, 1.0) * 255.0));
                                }
                            }
                        }
                        return .{
                            .rgba = out,
                            .bearing_x = min_l,
                            .bearing_y = min_t,
                            .width = uw,
                            .height = uh,
                            .is_color = true,
                        };
                    }
                }
            }
        }

        const single = (try analyzeRunAlpha(gpa, &base_run, 0.0, 0.0)) orelse return null;
        defer gpa.free(single.alpha);
        const w: u32 = @intCast(single.bounds.right - single.bounds.left);
        const h: u32 = @intCast(single.bounds.bottom - single.bounds.top);
        const out = try gpa.alloc(u8, @as(usize, w) * @as(usize, h) * 4);
        for (single.alpha, 0..) |a, idx| {
            out[idx * 4 + 0] = a;
            out[idx * 4 + 1] = a;
            out[idx * 4 + 2] = a;
            out[idx * 4 + 3] = a;
        }
        return .{
            .rgba = out,
            .bearing_x = single.bounds.left,
            .bearing_y = single.bounds.top,
            .width = w,
            .height = h,
            .is_color = false,
        };
    }
};
