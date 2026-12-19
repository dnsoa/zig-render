//! Headerless FreeType 2 (`FT_FaceRec`, `.otf` CFF, variable axes, `CBDT` color emoji)
//! C ABI bindings and thread-safe ref-counted wrappers.

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("../core/ir.zig");
const types = @import("types.zig");
const ttf = @import("ttf.zig");

pub const FT_Pos = c_long;
pub const FT_Fixed = c_long;
pub const FT_Long = c_long;
pub const FT_ULong = c_ulong;

pub const FT_FACE_FLAG_MULTIPLE_MASTERS: FT_Long = 1 << 8;
pub const FT_FACE_FLAG_COLOR: FT_Long = 1 << 14;

pub const FT_LOAD_DEFAULT: i32 = 0x0;
pub const FT_LOAD_NO_SCALE: i32 = 1 << 0;
pub const FT_LOAD_RENDER: i32 = 1 << 2;
pub const FT_LOAD_TARGET_LIGHT: i32 = 1 << 16;
pub const FT_LOAD_COLOR: i32 = 1 << 20;

pub const FT_PIXEL_MODE_GRAY: u8 = 2;
pub const FT_PIXEL_MODE_BGRA: u8 = 7;

pub const FT_SFNT_OS2: c_uint = 2;

pub const FT_Vector = extern struct {
    x: FT_Pos = 0,
    y: FT_Pos = 0,
};

pub const FT_Matrix = extern struct {
    xx: FT_Fixed = 0x10000,
    xy: FT_Fixed = 0,
    yx: FT_Fixed = 0,
    yy: FT_Fixed = 0x10000,
};

pub const FT_BBox = extern struct {
    xMin: FT_Pos = 0,
    yMin: FT_Pos = 0,
    xMax: FT_Pos = 0,
    yMax: FT_Pos = 0,
};

pub const FT_Generic = extern struct {
    data: ?*anyopaque = null,
    finalizer: ?*const anyopaque = null,
};

pub const FT_ListRec = extern struct {
    head: ?*anyopaque = null,
    tail: ?*anyopaque = null,
};

pub const FT_Bitmap = extern struct {
    rows: c_uint = 0,
    width: c_uint = 0,
    pitch: c_int = 0,
    buffer: ?[*]u8 = null,
    num_grays: c_ushort = 0,
    pixel_mode: u8 = 0,
    palette_mode: u8 = 0,
    palette: ?*anyopaque = null,
};

pub const FT_Bitmap_Size = extern struct {
    height: i16 = 0,
    width: i16 = 0,
    size: FT_Pos = 0,
    x_ppem: FT_Pos = 0,
    y_ppem: FT_Pos = 0,
};

pub const FT_Glyph_Metrics = extern struct {
    width: FT_Pos = 0,
    height: FT_Pos = 0,
    horiBearingX: FT_Pos = 0,
    horiBearingY: FT_Pos = 0,
    horiAdvance: FT_Pos = 0,
    vertBearingX: FT_Pos = 0,
    vertBearingY: FT_Pos = 0,
    vertAdvance: FT_Pos = 0,
};

pub const FT_Size_Metrics = extern struct {
    x_ppem: c_ushort = 0,
    y_ppem: c_ushort = 0,
    x_scale: FT_Fixed = 0,
    y_scale: FT_Fixed = 0,
    ascender: FT_Pos = 0,
    descender: FT_Pos = 0,
    height: FT_Pos = 0,
    max_advance: FT_Pos = 0,
};

pub const FT_SizeRec = extern struct {
    face: ?*FT_FaceRec = null,
    generic: FT_Generic = .{},
    metrics: FT_Size_Metrics = .{},
    internal: ?*anyopaque = null,
};

pub const FT_Outline = extern struct {
    n_contours: c_ushort = 0,
    n_points: c_ushort = 0,
    points: ?[*]FT_Vector = null,
    tags: ?[*]u8 = null,
    contours: ?[*]c_ushort = null,
    flags: c_int = 0,
};

pub const FT_GlyphSlotRec = extern struct {
    library: ?*anyopaque = null,
    face: ?*FT_FaceRec = null,
    next: ?*FT_GlyphSlotRec = null,
    glyph_index: c_uint = 0,
    generic: FT_Generic = .{},
    metrics: FT_Glyph_Metrics = .{},
    linearHoriAdvance: FT_Fixed = 0,
    linearVertAdvance: FT_Fixed = 0,
    advance: FT_Vector = .{},
    format: c_uint = 0,
    bitmap: FT_Bitmap = .{},
    bitmap_left: c_int = 0,
    bitmap_top: c_int = 0,
    outline: FT_Outline = .{},
    num_subglyphs: c_uint = 0,
    subglyphs: ?*anyopaque = null,
    control_data: ?*anyopaque = null,
    control_len: c_long = 0,
    lsb_delta: FT_Pos = 0,
    rsb_delta: FT_Pos = 0,
    other: ?*anyopaque = null,
    internal: ?*anyopaque = null,
};

pub const FT_FaceRec = extern struct {
    num_faces: FT_Long = 0,
    face_index: FT_Long = 0,
    face_flags: FT_Long = 0,
    style_flags: FT_Long = 0,
    num_glyphs: FT_Long = 0,
    family_name: ?[*:0]const u8 = null,
    style_name: ?[*:0]const u8 = null,
    num_fixed_sizes: c_int = 0,
    available_sizes: ?[*]FT_Bitmap_Size = null,
    num_charmaps: c_int = 0,
    charmaps: ?*anyopaque = null,
    generic: FT_Generic = .{},
    bbox: FT_BBox = .{},
    units_per_EM: c_ushort = 0,
    ascender: c_short = 0,
    descender: c_short = 0,
    height: c_short = 0,
    max_advance_width: c_short = 0,
    max_advance_height: c_short = 0,
    underline_position: c_short = 0,
    underline_thickness: c_short = 0,
    glyph: ?*FT_GlyphSlotRec = null,
    size: ?*FT_SizeRec = null,
    charmap: ?*anyopaque = null,
    driver: ?*anyopaque = null,
    memory: ?*anyopaque = null,
    stream: ?*anyopaque = null,
    sizes_list: FT_ListRec = .{},
    autohint: FT_Generic = .{},
    extensions: ?*anyopaque = null,
    internal: ?*anyopaque = null,
};

pub const FT_Var_Axis = extern struct {
    name: ?[*:0]const u8 = null,
    minimum: FT_Fixed = 0,
    def: FT_Fixed = 0,
    maximum: FT_Fixed = 0,
    tag: FT_ULong = 0,
    strid: c_uint = 0,
};

pub const FT_MM_Var = extern struct {
    num_axis: c_uint = 0,
    num_designs: c_uint = 0,
    num_namedstyles: c_uint = 0,
    axis: ?[*]FT_Var_Axis = null,
    namedstyle: ?*anyopaque = null,
};

pub const TT_OS2 = extern struct {
    version: c_ushort = 0,
    xAvgCharWidth: c_short = 0,
    usWeightClass: c_ushort = 0,
    usWidthClass: c_ushort = 0,
    fsType: c_ushort = 0,
    ySubscriptXSize: c_short = 0,
    ySubscriptYSize: c_short = 0,
    ySubscriptXOffset: c_short = 0,
    ySubscriptYOffset: c_short = 0,
    ySuperscriptXSize: c_short = 0,
    ySuperscriptYSize: c_short = 0,
    ySuperscriptXOffset: c_short = 0,
    ySuperscriptYOffset: c_short = 0,
    yStrikeoutSize: c_short = 0,
    yStrikeoutPosition: c_short = 0,
};

const ft_c = if (types.use_freetype) struct {
    extern fn FT_Init_FreeType(alibrary: *?*anyopaque) c_int;
    extern fn FT_Done_FreeType(library: ?*anyopaque) c_int;
    extern fn FT_New_Memory_Face(
        library: ?*anyopaque,
        file_base: [*]const u8,
        file_size: FT_Long,
        face_index: FT_Long,
        aface: *?*FT_FaceRec,
    ) c_int;
    extern fn FT_Done_Face(face: ?*FT_FaceRec) c_int;
    extern fn FT_Get_Char_Index(face: ?*FT_FaceRec, charcode: FT_ULong) c_uint;
    extern fn FT_Set_Pixel_Sizes(face: ?*FT_FaceRec, pixel_width: c_uint, pixel_height: c_uint) c_int;
    extern fn FT_Select_Size(face: ?*FT_FaceRec, strike_index: c_int) c_int;
    extern fn FT_Load_Glyph(face: ?*FT_FaceRec, glyph_index: c_uint, load_flags: i32) c_int;
    extern fn FT_Set_Transform(face: ?*FT_FaceRec, matrix: ?*const FT_Matrix, delta: ?*const FT_Vector) void;
    extern fn FT_Get_MM_Var(face: ?*FT_FaceRec, amaster: *?*FT_MM_Var) c_int;
    extern fn FT_Done_MM_Var(library: ?*anyopaque, amaster: ?*FT_MM_Var) c_int;
    extern fn FT_Set_Var_Design_Coordinates(face: ?*FT_FaceRec, num_coords: c_uint, coords: ?[*]const FT_Fixed) c_int;
    extern fn FT_Get_Sfnt_Table(face: ?*FT_FaceRec, tag: c_uint) ?*const anyopaque;
} else struct {};

pub const FtLibrary = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    mu: types.AtomicSpinLock = .{},
    handle: ?*anyopaque = null,

    pub fn create(gpa: std.mem.Allocator) !*FtLibrary {
        const self = try gpa.create(FtLibrary);
        self.* = .{ .gpa = gpa };
        return self;
    }

    pub fn retain(self: *FtLibrary) *FtLibrary {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    pub fn release(self: *FtLibrary) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            if (comptime types.use_freetype) {
                if (self.handle) |h| _ = ft_c.FT_Done_FreeType(h);
            }
            const gpa = self.gpa;
            gpa.destroy(self);
        }
    }

    pub fn ensure(self: *FtLibrary) !*anyopaque {
        if (comptime !types.use_freetype) return error.FreeTypeUnavailable;
        self.mu.lock();
        defer self.mu.unlock();
        if (self.handle) |h| return h;
        var lib: ?*anyopaque = null;
        if (ft_c.FT_Init_FreeType(&lib) != 0 or lib == null) {
            return error.FreeTypeInitFailed;
        }
        self.handle = lib;
        return lib.?;
    }
};

pub const FtFace = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    mu: types.AtomicSpinLock = .{},
    lib: *FtLibrary,
    raw: ?*FT_FaceRec = null,
    backing: *ttf.SharedFontBytes,
    stable_id: u64,
    face_index: u32,
    has_color: bool,
    has_var: bool,

    pub fn createFromSharedBytes(
        gpa: std.mem.Allocator,
        lib: *FtLibrary,
        backing: *ttf.SharedFontBytes,
        face_index: u32,
    ) !*FtFace {
        if (comptime !types.use_freetype) return error.FreeTypeUnavailable;
        const bytes = backing.bytes;
        if (bytes.len < 12 or !ttf.TtfFont.looksLikeSfntHeader(bytes[0..@min(bytes.len, 64)])) {
            return error.InvalidFontData;
        }
        const lib_h = try lib.ensure();

        var raw_face: ?*FT_FaceRec = null;
        if (ft_c.FT_New_Memory_Face(lib_h, bytes.ptr, @intCast(bytes.len), @intCast(face_index), &raw_face) != 0 or raw_face == null) {
            return error.InvalidFontData;
        }
        errdefer _ = ft_c.FT_Done_Face(raw_face);

        const node = try gpa.create(FtFace);
        const flags = raw_face.?.face_flags;
        node.* = .{
            .gpa = gpa,
            .lib = lib.retain(),
            .raw = raw_face,
            .backing = backing.retain(),
            .stable_id = types.nextStableFontId(),
            .face_index = face_index,
            .has_color = (flags & FT_FACE_FLAG_COLOR) != 0,
            .has_var = (flags & FT_FACE_FLAG_MULTIPLE_MASTERS) != 0,
        };
        return node;
    }

    pub fn createFromBytes(
        gpa: std.mem.Allocator,
        lib: *FtLibrary,
        bytes: []const u8,
        face_index: u32,
    ) !*FtFace {
        if (comptime !types.use_freetype) return error.FreeTypeUnavailable;
        if (bytes.len < 12 or !ttf.TtfFont.looksLikeSfntHeader(bytes[0..@min(bytes.len, 64)])) {
            return error.InvalidFontData;
        }
        const backing = try ttf.SharedFontBytes.createCopy(gpa, bytes);
        defer backing.release();
        return createFromSharedBytes(gpa, lib, backing, face_index);
    }

    pub fn createFromPath(
        gpa: std.mem.Allocator,
        lib: *FtLibrary,
        path: []const u8,
        face_index: u32,
    ) ?*FtFace {
        if (comptime !types.use_freetype) return null;
        if (comptime !ttf.is_posix_fs) return null;
        const fd = std.posix.openat(std.posix.AT.FDCWD, path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0) catch return null;
        defer std.Io.Threaded.closeFd(fd);

        var hdr: [64]u8 = undefined;
        var hdr_len: usize = 0;
        while (hdr_len < hdr.len) {
            const n = std.posix.read(fd, hdr[hdr_len..]) catch return null;
            if (n == 0) break;
            hdr_len += n;
        }
        if (!ttf.TtfFont.looksLikeSfntHeader(hdr[0..hdr_len])) return null;

        const max_bytes: usize = 64 * 1024 * 1024;
        // Avoid std.posix.Stat (void on Linux in Zig 0.17) and statx (blocked on older Android seccomp).
        const lseek_sym = if (std.posix.lfs64_abi) std.posix.system.lseek64 else std.posix.system.lseek;
        const end_rc = lseek_sym(fd, 0, std.posix.SEEK.END);
        const file_size: ?usize = if (std.posix.errno(end_rc) == .SUCCESS)
            std.math.cast(usize, end_rc)
        else
            null;

        if (file_size) |sz| {
            if (sz > max_bytes or sz < hdr_len) return null;
            if (std.posix.mmap(null, sz, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0)) |mapped| {
                const backing = ttf.SharedFontBytes.createExternal(gpa, mapped, releaseMappedFontBytes, null) catch return null;
                defer backing.release();
                return createFromSharedBytes(gpa, lib, backing, face_index) catch null;
            } else |_| {}
            if (std.posix.errno(lseek_sym(fd, @intCast(hdr_len), std.posix.SEEK.SET)) != .SUCCESS) return null;
        }

        const owned = readFdIntoOwnedBytes(gpa, fd, hdr[0..hdr_len], file_size, max_bytes) catch return null;
        const backing = ttf.SharedFontBytes.createOwnedGpa(gpa, owned) catch {
            gpa.free(owned);
            return null;
        };
        defer backing.release();
        return createFromSharedBytes(gpa, lib, backing, face_index) catch null;
    }

    pub fn retain(self: *FtFace) *FtFace {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    pub fn release(self: *FtFace) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            if (comptime types.use_freetype) {
                if (self.raw) |r| _ = ft_c.FT_Done_Face(r);
            }
            const lib = self.lib;
            const backing = self.backing;
            const gpa = self.gpa;
            gpa.destroy(self);
            backing.release();
            lib.release();
        }
    }

    pub fn hasGlyph(self: *FtFace, cp: u21) bool {
        if (comptime !types.use_freetype) return false;
        self.mu.lock();
        defer self.mu.unlock();
        return ft_c.FT_Get_Char_Index(self.raw, @intCast(cp)) != 0;
    }

    pub fn glyphIndex(self: *FtFace, cp: u21) u16 {
        if (comptime !types.use_freetype) return 0;
        self.mu.lock();
        defer self.mu.unlock();
        const gid = ft_c.FT_Get_Char_Index(self.raw, @intCast(cp));
        return if (gid <= std.math.maxInt(u16)) @intCast(gid) else 0;
    }

    pub fn getMetrics(self: *FtFace, safe_size: f32) struct {
        ascent: f32,
        descent: f32,
        leading: f32,
        dec: types.FontDecorationMetrics,
    } {
        if (comptime !types.use_freetype) {
            const asc = @ceil(safe_size * 0.82);
            return .{
                .ascent = asc,
                .descent = @ceil(safe_size * 0.20),
                .leading = 0,
                .dec = types.defaultDecorationMetrics(safe_size, asc),
            };
        }
        self.mu.lock();
        defer self.mu.unlock();
        const raw = self.raw orelse {
            const asc = @ceil(safe_size * 0.82);
            return .{
                .ascent = asc,
                .descent = @ceil(safe_size * 0.20),
                .leading = 0,
                .dec = types.defaultDecorationMetrics(safe_size, asc),
            };
        };

        var asc: f32 = @ceil(safe_size * 0.82);
        var desc: f32 = @ceil(safe_size * 0.20);
        var lead: f32 = 0;

        if (raw.units_per_EM > 0) {
            const upm: f32 = @floatFromInt(raw.units_per_EM);
            const scale = safe_size / upm;
            if (raw.ascender != 0 or raw.descender != 0) {
                asc = @max(1.0, @as(f32, @floatFromInt(raw.ascender)) * scale);
                desc = @max(0.0, @as(f32, @floatFromInt(-raw.descender)) * scale);
                const h = @as(f32, @floatFromInt(raw.height)) * scale;
                lead = @max(0.0, h - (asc + desc));
            }
            var dec = types.defaultDecorationMetrics(safe_size, asc);
            if (raw.underline_thickness > 0) {
                const ul_t = @max(0.5, @as(f32, @floatFromInt(raw.underline_thickness)) * scale);
                dec.underline_thickness = ul_t;
                const ul_c = (-@as(f32, @floatFromInt(raw.underline_position)) * scale) + ul_t * 0.5;
                if (ul_c > 0.5) dec.underline_offset = ul_c;
            }
            if (ft_c.FT_Get_Sfnt_Table(raw, FT_SFNT_OS2)) |os2_raw| {
                const os2: *const TT_OS2 = @ptrCast(@alignCast(os2_raw));
                if (os2.yStrikeoutSize > 0) {
                    const st_t = @max(0.5, @as(f32, @floatFromInt(os2.yStrikeoutSize)) * scale);
                    dec.strikeout_thickness = st_t;
                    const st_c = (@as(f32, @floatFromInt(os2.yStrikeoutPosition)) * scale) - st_t * 0.5;
                    if (st_c > 0.5) dec.strikeout_offset = st_c;
                }
            }
            return .{ .ascent = asc, .descent = desc, .leading = lead, .dec = dec };
        }

        // Fixed-strike bitmap emoji fonts (e.g. CBDT with units_per_EM == 0)
        if (raw.num_fixed_sizes > 0) {
            asc = @max(1.0, safe_size * 0.85);
            desc = @max(0.0, safe_size * 0.15);
        }
        return .{
            .ascent = asc,
            .descent = desc,
            .leading = lead,
            .dec = types.defaultDecorationMetrics(safe_size, asc),
        };
    }

    pub fn resolveNormalizedAxes(
        self: *FtFace,
        requested: []const ir.FontVariation,
        out_buf: *[32]ir.FontVariation,
    ) usize {
        if (comptime !types.use_freetype) return 0;
        if (!self.has_var or requested.len == 0) return 0;
        self.mu.lock();
        defer self.mu.unlock();
        const raw = self.raw orelse return 0;
        var mm: ?*FT_MM_Var = null;
        if (ft_c.FT_Get_MM_Var(raw, &mm) != 0 or mm == null) return 0;
        defer _ = ft_c.FT_Done_MM_Var(self.lib.handle, mm);

        const axes = mm.?.axis orelse return 0;
        const n_axis: usize = @intCast(mm.?.num_axis);
        var count: usize = 0;

        for (requested) |req| {
            const req_tag: FT_ULong = std.mem.readInt(u32, &req.tag, .big);
            var matched_idx: ?usize = null;
            for (0..n_axis) |ai| {
                if (axes[ai].tag == req_tag) {
                    matched_idx = ai;
                    break;
                }
            }
            const ai = matched_idx orelse continue;
            const min_v: f32 = @as(f32, @floatFromInt(axes[ai].minimum)) / 65536.0;
            const max_v: f32 = @as(f32, @floatFromInt(axes[ai].maximum)) / 65536.0;
            const clamped = std.math.clamp(req.value, min_v, @max(min_v, max_v));

            var replaced = false;
            for (out_buf[0..count]) |*existing| {
                if (std.mem.eql(u8, &existing.tag, &req.tag)) {
                    existing.value = clamped;
                    replaced = true;
                    break;
                }
            }
            if (!replaced and count < out_buf.len) {
                out_buf[count] = .{ .tag = req.tag, .value = clamped };
                count += 1;
            }
        }
        return count;
    }

    fn applyVariationsLocked(self: *FtFace, variations: []const ir.FontVariation) void {
        if (comptime !types.use_freetype) return;
        const raw = self.raw orelse return;
        if (!self.has_var) return;
        var mm: ?*FT_MM_Var = null;
        if (ft_c.FT_Get_MM_Var(raw, &mm) != 0 or mm == null) return;
        defer _ = ft_c.FT_Done_MM_Var(self.lib.handle, mm);

        const axes = mm.?.axis orelse return;
        const n_axis: usize = @intCast(mm.?.num_axis);
        if (n_axis == 0 or n_axis > 64) return;
        var coords: [64]FT_Fixed = undefined;
        for (0..n_axis) |ai| {
            coords[ai] = axes[ai].def;
            for (variations) |v| {
                const v_tag: FT_ULong = std.mem.readInt(u32, &v.tag, .big);
                if (axes[ai].tag == v_tag) {
                    const fx: FT_Fixed = @intFromFloat(@round(v.value * 65536.0));
                    coords[ai] = std.math.clamp(fx, axes[ai].minimum, axes[ai].maximum);
                }
            }
        }
        _ = ft_c.FT_Set_Var_Design_Coordinates(raw, @intCast(n_axis), &coords);
    }
};

pub const FtFaceInstance = struct {
    gpa: std.mem.Allocator,
    refs: std.atomic.Value(u32) = .init(1),
    face: *FtFace,
    variations: []const ir.FontVariation,
    font_hash: u64,
    oblique: f32,

    pub fn create(
        gpa: std.mem.Allocator,
        face: *FtFace,
        requested_vars: []const ir.FontVariation,
        oblique: f32,
    ) !*FtFaceInstance {
        var norm_buf: [32]ir.FontVariation = undefined;
        const n_norm = face.resolveNormalizedAxes(requested_vars, &norm_buf);
        const owned_vars: []const ir.FontVariation = if (n_norm > 0)
            try gpa.dupe(ir.FontVariation, norm_buf[0..n_norm])
        else
            &.{};
        errdefer if (owned_vars.len > 0) gpa.free(owned_vars);

        var eff_oblique = oblique;
        for (owned_vars) |v| {
            if (std.mem.eql(u8, &v.tag, "ital") or std.mem.eql(u8, &v.tag, "slnt")) {
                eff_oblique = 0;
                break;
            }
        }
        const node = try gpa.create(FtFaceInstance);
        var fhash = types.computeFontHash(face.stable_id, face.face_index, owned_vars);
        if (@abs(eff_oblique) > 0.01) {
            fhash ^= @as(u64, @intFromFloat(@abs(eff_oblique) * 1000.0)) << 1;
        }
        node.* = .{
            .gpa = gpa,
            .face = face.retain(),
            .variations = owned_vars,
            .font_hash = fhash,
            .oblique = eff_oblique,
        };
        return node;
    }

    pub fn retain(self: *FtFaceInstance) *FtFaceInstance {
        _ = self.refs.fetchAdd(1, .monotonic);
        return self;
    }

    pub fn release(self: *FtFaceInstance) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const gpa = self.gpa;
            if (self.variations.len > 0) gpa.free(self.variations);
            self.face.release();
            gpa.destroy(self);
        }
    }
};

pub const FtRasterBitmap = struct {
    rgba: []u8,
    width: u32,
    height: u32,
    bearing_x: i32,
    bearing_y: i32,
    is_color: bool,
};

fn resampleRgbaBilinear(
    gpa: std.mem.Allocator,
    src: []const u8,
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
) ![]u8 {
    const out = try gpa.alloc(u8, @as(usize, dw) * @as(usize, dh) * 4);
    for (0..dh) |dy| {
        const sy_f = (@as(f32, @floatFromInt(dy)) + 0.5) * (@as(f32, @floatFromInt(sh)) / @as(f32, @floatFromInt(dh))) - 0.5;
        const y0: usize = @intFromFloat(std.math.clamp(@floor(sy_f), 0.0, @as(f32, @floatFromInt(sh - 1))));
        const y1: usize = @min(y0 + 1, sh - 1);
        const fy = std.math.clamp(sy_f - @as(f32, @floatFromInt(y0)), 0.0, 1.0);
        for (0..dw) |dx| {
            const sx_f = (@as(f32, @floatFromInt(dx)) + 0.5) * (@as(f32, @floatFromInt(sw)) / @as(f32, @floatFromInt(dw))) - 0.5;
            const x0: usize = @intFromFloat(std.math.clamp(@floor(sx_f), 0.0, @as(f32, @floatFromInt(sw - 1))));
            const x1: usize = @min(x0 + 1, sw - 1);
            const fx = std.math.clamp(sx_f - @as(f32, @floatFromInt(x0)), 0.0, 1.0);

            const p00 = (y0 * sw + x0) * 4;
            const p10 = (y0 * sw + x1) * 4;
            const p01 = (y1 * sw + x0) * 4;
            const p11 = (y1 * sw + x1) * 4;
            const dst = (dy * dw + dx) * 4;
            for (0..4) |ch| {
                const v0 = @as(f32, @floatFromInt(src[p00 + ch])) * (1.0 - fx) + @as(f32, @floatFromInt(src[p10 + ch])) * fx;
                const v1 = @as(f32, @floatFromInt(src[p01 + ch])) * (1.0 - fx) + @as(f32, @floatFromInt(src[p11 + ch])) * fx;
                const v = v0 * (1.0 - fy) + v1 * fy;
                out[dst + ch] = @intFromFloat(@round(std.math.clamp(v, 0.0, 255.0)));
            }
        }
    }
    return out;
}

pub fn rasterizeFaceInstance(
    gpa: std.mem.Allocator,
    raw_inst: *anyopaque,
    glyph_id: u16,
    font_size: f32,
    raster_scale: f32,
    want_color: bool,
) !?FtRasterBitmap {
    if (comptime !types.use_freetype) return null;
    if (glyph_id == 0 or !std.math.isFinite(font_size) or !std.math.isFinite(raster_scale)) return null;
    const px_f = font_size * raster_scale;
    if (px_f <= 0.5 or px_f > 2044.0) return null;

    const inst: *FtFaceInstance = @ptrCast(@alignCast(raw_inst));
    const face = inst.face;
    face.mu.lock();
    defer face.mu.unlock();
    const raw = face.raw orelse return null;

    const px_u: c_uint = @max(@as(c_uint, 1), @as(c_uint, @intFromFloat(@round(px_f))));
    var strike_scale: f32 = 1.0;
    if (ft_c.FT_Set_Pixel_Sizes(raw, 0, px_u) != 0) {
        if (raw.num_fixed_sizes > 0 and raw.available_sizes != null) {
            const strikes = raw.available_sizes.?[0..@intCast(raw.num_fixed_sizes)];
            var best_i: usize = 0;
            var best_diff: f32 = std.math.inf(f32);
            for (strikes, 0..) |s, si| {
                const sh: f32 = @floatFromInt(@max(s.height, 1));
                const d = @abs(sh - px_f);
                if (d < best_diff) {
                    best_diff = d;
                    best_i = si;
                }
            }
            if (ft_c.FT_Select_Size(raw, @intCast(best_i)) != 0) return null;
            const sh: f32 = @floatFromInt(@max(strikes[best_i].height, 1));
            strike_scale = px_f / sh;
        } else {
            return null;
        }
    }

    face.applyVariationsLocked(inst.variations);
    const apply_oblique = (!face.has_color and @abs(inst.oblique) > 0.01);
    if (apply_oblique) {
        const shear: FT_Fixed = @intFromFloat(@round(inst.oblique * 65536.0));
        const mat = FT_Matrix{ .xx = 0x10000, .xy = shear, .yx = 0, .yy = 0x10000 };
        ft_c.FT_Set_Transform(raw, &mat, null);
    }
    defer if (apply_oblique) ft_c.FT_Set_Transform(raw, null, null);

    const load_flags: i32 = FT_LOAD_RENDER | (if (want_color or face.has_color) FT_LOAD_COLOR else FT_LOAD_TARGET_LIGHT);
    if (ft_c.FT_Load_Glyph(raw, glyph_id, load_flags) != 0) return null;

    const slot = raw.glyph orelse return null;
    const bmp = slot.bitmap;
    if (bmp.width == 0 or bmp.rows == 0 or bmp.buffer == null) return null;

    const w: u32 = @intCast(bmp.width);
    const h: u32 = @intCast(bmp.rows);
    if (w > 2048 or h > 2048) return null;

    const buf = bmp.buffer.?;
    const is_bgra = (bmp.pixel_mode == FT_PIXEL_MODE_BGRA);
    if (bmp.pixel_mode != FT_PIXEL_MODE_GRAY and !is_bgra) return null;

    const rgba = try gpa.alloc(u8, @as(usize, w) * @as(usize, h) * 4);
    errdefer gpa.free(rgba);

    const pitch_abs: usize = @intCast(if (bmp.pitch >= 0) bmp.pitch else -bmp.pitch);
    for (0..h) |y| {
        const src_row_idx: usize = if (bmp.pitch >= 0) y else (h - 1 - y);
        const src_row = buf + src_row_idx * pitch_abs;
        const dst_row = y * @as(usize, w) * 4;
        if (is_bgra) {
            for (0..w) |x| {
                const s = x * 4;
                const d = dst_row + x * 4;
                rgba[d + 0] = src_row[s + 2];
                rgba[d + 1] = src_row[s + 1];
                rgba[d + 2] = src_row[s + 0];
                rgba[d + 3] = src_row[s + 3];
            }
        } else {
            for (0..w) |x| {
                const a = src_row[x];
                const d = dst_row + x * 4;
                rgba[d + 0] = a;
                rgba[d + 1] = a;
                rgba[d + 2] = a;
                rgba[d + 3] = a;
            }
        }
    }

    var out_rgba = rgba;
    var out_w = w;
    var out_h = h;
    var out_bx: i32 = slot.bitmap_left;
    var out_by: i32 = -slot.bitmap_top;

    if (is_bgra and @abs(strike_scale - 1.0) > 0.05) {
        const dw: u32 = std.math.clamp(@as(u32, @intFromFloat(@round(@as(f32, @floatFromInt(w)) * strike_scale))), 1, 2044);
        const dh: u32 = std.math.clamp(@as(u32, @intFromFloat(@round(@as(f32, @floatFromInt(h)) * strike_scale))), 1, 2044);
        const scaled = try resampleRgbaBilinear(gpa, rgba, w, h, dw, dh);
        gpa.free(rgba);
        out_rgba = scaled;
        out_w = dw;
        out_h = dh;
        out_bx = @intFromFloat(@round(@as(f32, @floatFromInt(slot.bitmap_left)) * strike_scale));
        out_by = @intFromFloat(@round(@as(f32, @floatFromInt(-slot.bitmap_top)) * strike_scale));
    }

    return .{
        .rgba = out_rgba,
        .width = out_w,
        .height = out_h,
        .bearing_x = out_bx,
        .bearing_y = out_by,
        .is_color = is_bgra,
    };
}

fn releaseMappedFontBytes(_: ?*anyopaque, bytes: []const u8) void {
    if (comptime !ttf.is_posix_fs) return;
    if (bytes.len == 0) return;
    const aligned: [*]align(std.heap.page_size_min) const u8 = @ptrCast(@alignCast(bytes.ptr));
    std.posix.munmap(aligned[0..bytes.len]);
}

fn readFdIntoOwnedBytes(
    gpa: std.mem.Allocator,
    fd: std.posix.fd_t,
    hdr: []const u8,
    known_size: ?usize,
    max_bytes: usize,
) ![]u8 {
    if (comptime !ttf.is_posix_fs) return error.Unsupported;
    if (hdr.len > max_bytes or (known_size orelse 0) > max_bytes) return error.FileTooBig;

    var buf = try std.ArrayListUnmanaged(u8).initCapacity(gpa, @max(known_size orelse hdr.len, hdr.len));
    errdefer buf.deinit(gpa);
    buf.appendSliceAssumeCapacity(hdr);

    while (buf.items.len < buf.capacity) {
        const n = try std.posix.read(fd, buf.unusedCapacitySlice());
        if (n == 0) break;
        buf.items.len += n;
    }

    var chunk: [32768]u8 = undefined;
    while (true) {
        const n = try std.posix.read(fd, &chunk);
        if (n == 0) break;
        if (buf.items.len + n > max_bytes) return error.FileTooBig;
        try buf.appendSlice(gpa, chunk[0..n]);
    }

    if (buf.items.len == buf.capacity) {
        const owned = buf.items;
        buf = .empty;
        return owned;
    }
    return buf.toOwnedSlice(gpa);
}

test "FtFace retains FtLibrary past owner release without UAF" {
    if (comptime !types.use_freetype) return;
    const gpa = std.testing.allocator;
    const ttf_bytes = try ttf.buildMinimalTestTtf(gpa);
    defer gpa.free(ttf_bytes);

    const lib = try FtLibrary.create(gpa);
    const face = try FtFace.createFromBytes(gpa, lib, ttf_bytes, 0);
    const inst = try FtFaceInstance.create(gpa, face, &.{}, 0);
    face.release();

    try std.testing.expectEqual(@as(u32, 2), lib.refs.load(.acquire));
    lib.release();

    try std.testing.expectEqual(@as(u32, 1), lib.refs.load(.acquire));
    try std.testing.expect(lib.handle != null);
    try std.testing.expect(inst.face.hasGlyph('A'));
    try std.testing.expect(inst.face.getMetrics(16.0).ascent > 0);
    inst.release();
}

test "Issue #70: FtFace.createFromPath mmaps file zero-copy and unmaps cleanly on release" {
    if (comptime !types.use_freetype or !ttf.is_posix_fs) return;
    const gpa = std.testing.allocator;
    const f0 = try ttf.buildTestTtfWithMeta(gpa, .{ .family = "TtcFamA", .weight = 400, .advance_w = 500 });
    defer gpa.free(f0);
    const f1 = try ttf.buildTestTtfWithMeta(gpa, .{ .family = "TtcFamB", .weight = 700, .advance_w = 600 });
    defer gpa.free(f1);
    const ttc = try ttf.buildTestTtc2Faces(gpa, f0, f1);
    defer gpa.free(ttc);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "test.ttc", .data = ttc });
    const path = try gpa.print(".zig-cache/tmp/{s}/test.ttc", .{&tmp.sub_path});
    defer gpa.free(path);

    const lib = try FtLibrary.create(gpa);
    defer lib.release();

    const face0 = FtFace.createFromPath(gpa, lib, path, 0) orelse return error.UnexpectedNull;
    defer face0.release();
    try std.testing.expect(face0.backing.ownership == .external);
    try std.testing.expectEqual(ttc.len, face0.backing.bytes.len);
    try std.testing.expect(face0.hasGlyph('A'));

    const face1 = try FtFace.createFromSharedBytes(gpa, lib, face0.backing, 1);
    defer face1.release();
    try std.testing.expectEqual(face0.backing, face1.backing);
    try std.testing.expectEqual(@as(u32, 2), face0.backing.refs.load(.acquire));
    try std.testing.expect(face1.hasGlyph('A'));
}

test "Issue #70: readFdIntoOwnedBytes pre-allocates exact size with single allocation (zero realloc)" {
    if (comptime !ttf.is_posix_fs) return;
    const gpa = std.testing.allocator;

    const data = try gpa.alloc(u8, 128 * 1024);
    defer gpa.free(data);
    for (data, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "blob.bin", .data = data });
    const path = try gpa.print(".zig-cache/tmp/{s}/blob.bin", .{&tmp.sub_path});
    defer gpa.free(path);

    const fd = try std.posix.openat(std.posix.AT.FDCWD, path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    defer std.Io.Threaded.closeFd(fd);

    var hdr: [64]u8 = undefined;
    var hdr_len: usize = 0;
    while (hdr_len < hdr.len) {
        const n = try std.posix.read(fd, hdr[hdr_len..]);
        if (n == 0) break;
        hdr_len += n;
    }

    const CountingAllocator = struct {
        inner: std.mem.Allocator,
        alloc_count: usize = 0,
        resize_count: usize = 0,
        remap_count: usize = 0,

        fn allocator(self: *@This()) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &vtable };
        }

        const vtable: std.mem.Allocator.VTable = .{
            .alloc = alloc,
            .resize = resize,
            .remap = remap,
            .free = free,
        };

        fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.alloc_count += 1;
            return self.inner.rawAlloc(len, alignment, ret_addr);
        }

        fn resize(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.resize_count += 1;
            return self.inner.rawResize(buf, alignment, new_len, ret_addr);
        }

        fn remap(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.remap_count += 1;
            return self.inner.rawRemap(buf, alignment, new_len, ret_addr);
        }

        fn free(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.inner.rawFree(buf, alignment, ret_addr);
        }
    };

    var counter: CountingAllocator = .{ .inner = gpa };
    const owned = try readFdIntoOwnedBytes(counter.allocator(), fd, hdr[0..hdr_len], data.len, 64 * 1024 * 1024);
    defer counter.allocator().free(owned);

    try std.testing.expectEqual(@as(usize, 1), counter.alloc_count);
    try std.testing.expectEqual(@as(usize, 0), counter.resize_count);
    try std.testing.expectEqual(@as(usize, 0), counter.remap_count);
    try std.testing.expectEqualSlices(u8, data, owned);
}

test "Issue #70: FtFace.createFromPath OOM cleanup leaks zero memory or mappings" {
    if (comptime !types.use_freetype or !ttf.is_posix_fs) return;
    const base_gpa = std.testing.allocator;
    const ttf_bytes = try ttf.buildMinimalTestTtf(base_gpa);
    defer base_gpa.free(ttf_bytes);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "oom.ttf", .data = ttf_bytes });
    const path = try base_gpa.print(".zig-cache/tmp/{s}/oom.ttf", .{&tmp.sub_path});
    defer base_gpa.free(path);

    const lib = try FtLibrary.create(base_gpa);
    defer lib.release();

    for (0..8) |fail_idx| {
        var failing = std.testing.FailingAllocator.init(base_gpa, .{ .fail_index = fail_idx });
        if (FtFace.createFromPath(failing.allocator(), lib, path, 0)) |face| {
            face.release();
        }
    }
}
