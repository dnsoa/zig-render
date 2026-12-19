//! Pure-Zig Unicode UAX #29 extended grapheme cluster and UAX #14 line-breaking engine.
//! Zero C dependencies; uses compact sorted range tables (< 35 KB) with comptime overlap checks.

const std = @import("std");

pub const GraphemeBreakProp = enum(u4) {
    other,
    cr,
    lf,
    control,
    extend,
    zwj,
    regional_indicator,
    prepend,
    spacing_mark,
    l,
    v,
    t,
    lv,
    lvt,
};

pub const IndicConjunctBreak = enum(u2) {
    none,
    linker,
    consonant,
    extend,
};

pub const Presentation = enum(u8) {
    default_text,
    default_emoji,
    force_text,
    force_emoji,
};

pub const LineBreakClass = enum(u8) {
    bk,
    cr,
    lf,
    nl,
    sp,
    zw,
    wj,
    gl,
    cl,
    cp,
    ex,
    is,
    sy,
    op,
    ns,
    hy,
    ba,
    cb,
    id,
    al,
    nu,
    pr,
    po,
    cm,
};

pub const LineBreakKind = enum(u8) {
    none,
    allowed,
    mandatory,
};

pub const GraphemeSpan = struct {
    start: usize,
    end: usize,
};

pub const GraphemeCluster = struct {
    start: u32,
    end: u32,
    is_hard_break: bool,
    is_whitespace: bool,
    is_placeholder: bool,
    is_cjk_breakable: bool,
    presentation: Presentation,
    break_before: LineBreakKind,
};

const Range = struct {
    lo: u21,
    hi: u21,
};

const PropRange = struct {
    lo: u21,
    hi: u21,
    prop: GraphemeBreakProp,
};

const InCbRange = struct {
    lo: u21,
    hi: u21,
    kind: IndicConjunctBreak,
};

const DecodedCp = struct {
    cp: u21,
    next: usize,
};

pub fn decodeUtf8Next(text: []const u8, pos: usize) DecodedCp {
    if (pos >= text.len) return .{ .cp = 0, .next = pos };
    const seq_len = std.unicode.utf8ByteSequenceLength(text[pos]) catch {
        return .{ .cp = 0xFFFD, .next = pos + 1 };
    };
    if (pos + seq_len > text.len) {
        return .{ .cp = 0xFFFD, .next = pos + 1 };
    }
    const cp = std.unicode.utf8Decode(text[pos .. pos + seq_len]) catch {
        return .{ .cp = 0xFFFD, .next = pos + 1 };
    };
    return .{ .cp = cp, .next = pos + seq_len };
}

// Sorted, non-overlapping UAX #29 Grapheme_Cluster_Break ranges (Unicode 15.1/16.0).
// Hangul Syllables (0xAC00..0xD7A3) are computed O(1) in `graphemeBreakProp`.
const gcb_ranges = [_]PropRange{
    .{ .lo = 0x0000, .hi = 0x0009, .prop = .control },
    .{ .lo = 0x000A, .hi = 0x000A, .prop = .lf },
    .{ .lo = 0x000B, .hi = 0x000C, .prop = .control },
    .{ .lo = 0x000D, .hi = 0x000D, .prop = .cr },
    .{ .lo = 0x000E, .hi = 0x001F, .prop = .control },
    .{ .lo = 0x007F, .hi = 0x009F, .prop = .control },
    .{ .lo = 0x00AD, .hi = 0x00AD, .prop = .control },
    .{ .lo = 0x0300, .hi = 0x036F, .prop = .extend },
    .{ .lo = 0x0483, .hi = 0x0489, .prop = .extend },
    .{ .lo = 0x0591, .hi = 0x05BD, .prop = .extend },
    .{ .lo = 0x05BF, .hi = 0x05BF, .prop = .extend },
    .{ .lo = 0x05C1, .hi = 0x05C2, .prop = .extend },
    .{ .lo = 0x05C4, .hi = 0x05C5, .prop = .extend },
    .{ .lo = 0x05C7, .hi = 0x05C7, .prop = .extend },
    .{ .lo = 0x0600, .hi = 0x0605, .prop = .prepend },
    .{ .lo = 0x0610, .hi = 0x061A, .prop = .extend },
    .{ .lo = 0x061C, .hi = 0x061C, .prop = .control },
    .{ .lo = 0x064B, .hi = 0x065F, .prop = .extend },
    .{ .lo = 0x0670, .hi = 0x0670, .prop = .extend },
    .{ .lo = 0x06D6, .hi = 0x06DC, .prop = .extend },
    .{ .lo = 0x06DD, .hi = 0x06DD, .prop = .prepend },
    .{ .lo = 0x06DF, .hi = 0x06E4, .prop = .extend },
    .{ .lo = 0x06E7, .hi = 0x06E8, .prop = .extend },
    .{ .lo = 0x06EA, .hi = 0x06ED, .prop = .extend },
    .{ .lo = 0x070F, .hi = 0x070F, .prop = .prepend },
    .{ .lo = 0x0711, .hi = 0x0711, .prop = .extend },
    .{ .lo = 0x0730, .hi = 0x074A, .prop = .extend },
    .{ .lo = 0x07A6, .hi = 0x07B0, .prop = .extend },
    .{ .lo = 0x07EB, .hi = 0x07F3, .prop = .extend },
    .{ .lo = 0x07FD, .hi = 0x07FD, .prop = .extend },
    .{ .lo = 0x0816, .hi = 0x0819, .prop = .extend },
    .{ .lo = 0x081B, .hi = 0x0823, .prop = .extend },
    .{ .lo = 0x0825, .hi = 0x0827, .prop = .extend },
    .{ .lo = 0x0829, .hi = 0x082D, .prop = .extend },
    .{ .lo = 0x0859, .hi = 0x085B, .prop = .extend },
    .{ .lo = 0x0890, .hi = 0x0891, .prop = .prepend },
    .{ .lo = 0x0898, .hi = 0x089F, .prop = .extend },
    .{ .lo = 0x08CA, .hi = 0x08E1, .prop = .extend },
    .{ .lo = 0x08E2, .hi = 0x08E2, .prop = .prepend },
    .{ .lo = 0x08E3, .hi = 0x0902, .prop = .extend },
    .{ .lo = 0x0903, .hi = 0x0903, .prop = .spacing_mark },
    .{ .lo = 0x093A, .hi = 0x093A, .prop = .extend },
    .{ .lo = 0x093B, .hi = 0x093B, .prop = .spacing_mark },
    .{ .lo = 0x093C, .hi = 0x093C, .prop = .extend },
    .{ .lo = 0x093E, .hi = 0x0940, .prop = .spacing_mark },
    .{ .lo = 0x0941, .hi = 0x0948, .prop = .extend },
    .{ .lo = 0x0949, .hi = 0x094C, .prop = .spacing_mark },
    .{ .lo = 0x094D, .hi = 0x094D, .prop = .extend },
    .{ .lo = 0x094E, .hi = 0x094F, .prop = .spacing_mark },
    .{ .lo = 0x0951, .hi = 0x0957, .prop = .extend },
    .{ .lo = 0x0962, .hi = 0x0963, .prop = .extend },
    .{ .lo = 0x0981, .hi = 0x0981, .prop = .extend },
    .{ .lo = 0x0982, .hi = 0x0983, .prop = .spacing_mark },
    .{ .lo = 0x09BC, .hi = 0x09BC, .prop = .extend },
    .{ .lo = 0x09BE, .hi = 0x09BE, .prop = .extend },
    .{ .lo = 0x09BF, .hi = 0x09C0, .prop = .spacing_mark },
    .{ .lo = 0x09C1, .hi = 0x09C4, .prop = .extend },
    .{ .lo = 0x09C7, .hi = 0x09C8, .prop = .spacing_mark },
    .{ .lo = 0x09CB, .hi = 0x09CC, .prop = .spacing_mark },
    .{ .lo = 0x09CD, .hi = 0x09CD, .prop = .extend },
    .{ .lo = 0x09D7, .hi = 0x09D7, .prop = .extend },
    .{ .lo = 0x09E2, .hi = 0x09E3, .prop = .extend },
    .{ .lo = 0x09FE, .hi = 0x09FE, .prop = .extend },
    .{ .lo = 0x0A01, .hi = 0x0A02, .prop = .extend },
    .{ .lo = 0x0A03, .hi = 0x0A03, .prop = .spacing_mark },
    .{ .lo = 0x0A3C, .hi = 0x0A3C, .prop = .extend },
    .{ .lo = 0x0A3E, .hi = 0x0A40, .prop = .spacing_mark },
    .{ .lo = 0x0A41, .hi = 0x0A4D, .prop = .extend },
    .{ .lo = 0x0A81, .hi = 0x0A82, .prop = .extend },
    .{ .lo = 0x0A83, .hi = 0x0A83, .prop = .spacing_mark },
    .{ .lo = 0x0ABC, .hi = 0x0ABC, .prop = .extend },
    .{ .lo = 0x0ABE, .hi = 0x0AC0, .prop = .spacing_mark },
    .{ .lo = 0x0AC1, .hi = 0x0AC8, .prop = .extend },
    .{ .lo = 0x0AC9, .hi = 0x0AC9, .prop = .spacing_mark },
    .{ .lo = 0x0ACB, .hi = 0x0ACC, .prop = .spacing_mark },
    .{ .lo = 0x0ACD, .hi = 0x0ACD, .prop = .extend },
    .{ .lo = 0x0AE2, .hi = 0x0AE3, .prop = .extend },
    .{ .lo = 0x0B01, .hi = 0x0B01, .prop = .extend },
    .{ .lo = 0x0B02, .hi = 0x0B03, .prop = .spacing_mark },
    .{ .lo = 0x0B3C, .hi = 0x0B3C, .prop = .extend },
    .{ .lo = 0x0B3E, .hi = 0x0B3F, .prop = .extend },
    .{ .lo = 0x0B40, .hi = 0x0B40, .prop = .spacing_mark },
    .{ .lo = 0x0B41, .hi = 0x0B44, .prop = .extend },
    .{ .lo = 0x0B47, .hi = 0x0B48, .prop = .spacing_mark },
    .{ .lo = 0x0B4B, .hi = 0x0B4C, .prop = .spacing_mark },
    .{ .lo = 0x0B4D, .hi = 0x0B4D, .prop = .extend },
    .{ .lo = 0x0B56, .hi = 0x0B57, .prop = .extend },
    .{ .lo = 0x0B82, .hi = 0x0B82, .prop = .extend },
    .{ .lo = 0x0BBE, .hi = 0x0BBE, .prop = .extend },
    .{ .lo = 0x0BBF, .hi = 0x0BBF, .prop = .spacing_mark },
    .{ .lo = 0x0BC0, .hi = 0x0BC0, .prop = .extend },
    .{ .lo = 0x0BC1, .hi = 0x0BC2, .prop = .spacing_mark },
    .{ .lo = 0x0BC6, .hi = 0x0BC8, .prop = .spacing_mark },
    .{ .lo = 0x0BCA, .hi = 0x0BCC, .prop = .spacing_mark },
    .{ .lo = 0x0BCD, .hi = 0x0BCD, .prop = .extend },
    .{ .lo = 0x0BD7, .hi = 0x0BD7, .prop = .extend },
    .{ .lo = 0x0C00, .hi = 0x0C00, .prop = .extend },
    .{ .lo = 0x0C01, .hi = 0x0C03, .prop = .spacing_mark },
    .{ .lo = 0x0C3C, .hi = 0x0C40, .prop = .extend },
    .{ .lo = 0x0C41, .hi = 0x0C44, .prop = .spacing_mark },
    .{ .lo = 0x0C46, .hi = 0x0C4D, .prop = .extend },
    .{ .lo = 0x0C81, .hi = 0x0C81, .prop = .extend },
    .{ .lo = 0x0C82, .hi = 0x0C83, .prop = .spacing_mark },
    .{ .lo = 0x0CBC, .hi = 0x0CBC, .prop = .extend },
    .{ .lo = 0x0CBF, .hi = 0x0CBF, .prop = .extend },
    .{ .lo = 0x0CC0, .hi = 0x0CC4, .prop = .spacing_mark },
    .{ .lo = 0x0CC6, .hi = 0x0CC6, .prop = .extend },
    .{ .lo = 0x0CC7, .hi = 0x0CC8, .prop = .spacing_mark },
    .{ .lo = 0x0CCA, .hi = 0x0CCB, .prop = .spacing_mark },
    .{ .lo = 0x0CCC, .hi = 0x0CCD, .prop = .extend },
    .{ .lo = 0x0CD5, .hi = 0x0CD6, .prop = .extend },
    .{ .lo = 0x0D00, .hi = 0x0D01, .prop = .extend },
    .{ .lo = 0x0D02, .hi = 0x0D03, .prop = .spacing_mark },
    .{ .lo = 0x0D3B, .hi = 0x0D3C, .prop = .extend },
    .{ .lo = 0x0D3E, .hi = 0x0D3E, .prop = .extend },
    .{ .lo = 0x0D3F, .hi = 0x0D40, .prop = .spacing_mark },
    .{ .lo = 0x0D41, .hi = 0x0D44, .prop = .extend },
    .{ .lo = 0x0D46, .hi = 0x0D48, .prop = .spacing_mark },
    .{ .lo = 0x0D4A, .hi = 0x0D4C, .prop = .spacing_mark },
    .{ .lo = 0x0D4D, .hi = 0x0D4D, .prop = .extend },
    .{ .lo = 0x0D4E, .hi = 0x0D4E, .prop = .prepend },
    .{ .lo = 0x0D57, .hi = 0x0D57, .prop = .extend },
    .{ .lo = 0x0E31, .hi = 0x0E31, .prop = .extend },
    .{ .lo = 0x0E33, .hi = 0x0E33, .prop = .spacing_mark },
    .{ .lo = 0x0E34, .hi = 0x0E3A, .prop = .extend },
    .{ .lo = 0x0E47, .hi = 0x0E4E, .prop = .extend },
    .{ .lo = 0x0EB1, .hi = 0x0EB1, .prop = .extend },
    .{ .lo = 0x0EB3, .hi = 0x0EB3, .prop = .spacing_mark },
    .{ .lo = 0x0EB4, .hi = 0x0EBC, .prop = .extend },
    .{ .lo = 0x0EC8, .hi = 0x0ECE, .prop = .extend },
    .{ .lo = 0x0F18, .hi = 0x0F19, .prop = .extend },
    .{ .lo = 0x0F35, .hi = 0x0F35, .prop = .extend },
    .{ .lo = 0x0F37, .hi = 0x0F37, .prop = .extend },
    .{ .lo = 0x0F39, .hi = 0x0F39, .prop = .extend },
    .{ .lo = 0x0F3E, .hi = 0x0F3F, .prop = .spacing_mark },
    .{ .lo = 0x0F71, .hi = 0x0F7E, .prop = .extend },
    .{ .lo = 0x0F7F, .hi = 0x0F7F, .prop = .spacing_mark },
    .{ .lo = 0x0F80, .hi = 0x0F84, .prop = .extend },
    .{ .lo = 0x0F86, .hi = 0x0F87, .prop = .extend },
    .{ .lo = 0x0F8D, .hi = 0x0FBC, .prop = .extend },
    .{ .lo = 0x102D, .hi = 0x1030, .prop = .extend },
    .{ .lo = 0x1031, .hi = 0x1031, .prop = .spacing_mark },
    .{ .lo = 0x1032, .hi = 0x1037, .prop = .extend },
    .{ .lo = 0x1039, .hi = 0x103A, .prop = .extend },
    .{ .lo = 0x103B, .hi = 0x103C, .prop = .spacing_mark },
    .{ .lo = 0x103D, .hi = 0x103E, .prop = .extend },
    .{ .lo = 0x1100, .hi = 0x115F, .prop = .l },
    .{ .lo = 0x1160, .hi = 0x11A7, .prop = .v },
    .{ .lo = 0x11A8, .hi = 0x11FF, .prop = .t },
    .{ .lo = 0x17B4, .hi = 0x17B5, .prop = .extend },
    .{ .lo = 0x17B6, .hi = 0x17B6, .prop = .spacing_mark },
    .{ .lo = 0x17B7, .hi = 0x17BD, .prop = .extend },
    .{ .lo = 0x17BE, .hi = 0x17C5, .prop = .spacing_mark },
    .{ .lo = 0x17C6, .hi = 0x17C6, .prop = .extend },
    .{ .lo = 0x17C7, .hi = 0x17C8, .prop = .spacing_mark },
    .{ .lo = 0x17C9, .hi = 0x17D3, .prop = .extend },
    .{ .lo = 0x180B, .hi = 0x180D, .prop = .extend },
    .{ .lo = 0x180E, .hi = 0x180E, .prop = .control },
    .{ .lo = 0x180F, .hi = 0x180F, .prop = .extend },
    .{ .lo = 0x1AB0, .hi = 0x1ACE, .prop = .extend },
    .{ .lo = 0x1DC0, .hi = 0x1DFF, .prop = .extend },
    .{ .lo = 0x200B, .hi = 0x200B, .prop = .control },
    .{ .lo = 0x200C, .hi = 0x200C, .prop = .extend },
    .{ .lo = 0x200D, .hi = 0x200D, .prop = .zwj },
    .{ .lo = 0x200E, .hi = 0x200F, .prop = .control },
    .{ .lo = 0x2028, .hi = 0x202E, .prop = .control },
    .{ .lo = 0x2060, .hi = 0x2064, .prop = .control },
    .{ .lo = 0x2066, .hi = 0x206F, .prop = .control },
    .{ .lo = 0x20D0, .hi = 0x20F0, .prop = .extend },
    .{ .lo = 0x2CEF, .hi = 0x2CF1, .prop = .extend },
    .{ .lo = 0x2DE0, .hi = 0x2DFF, .prop = .extend },
    .{ .lo = 0x302A, .hi = 0x302F, .prop = .extend },
    .{ .lo = 0x3099, .hi = 0x309A, .prop = .extend },
    .{ .lo = 0xA66F, .hi = 0xA672, .prop = .extend },
    .{ .lo = 0xA674, .hi = 0xA67D, .prop = .extend },
    .{ .lo = 0xA69E, .hi = 0xA69F, .prop = .extend },
    .{ .lo = 0xA960, .hi = 0xA97C, .prop = .l },
    .{ .lo = 0xD7B0, .hi = 0xD7C6, .prop = .v },
    .{ .lo = 0xD7CB, .hi = 0xD7FB, .prop = .t },
    .{ .lo = 0xFE00, .hi = 0xFE0F, .prop = .extend },
    .{ .lo = 0xFE20, .hi = 0xFE2F, .prop = .extend },
    .{ .lo = 0xFEFF, .hi = 0xFEFF, .prop = .control },
    .{ .lo = 0xFF9E, .hi = 0xFF9F, .prop = .extend },
    .{ .lo = 0xFFF9, .hi = 0xFFFB, .prop = .control },
    .{ .lo = 0x110BD, .hi = 0x110BD, .prop = .prepend },
    .{ .lo = 0x110CD, .hi = 0x110CD, .prop = .prepend },
    .{ .lo = 0x111C2, .hi = 0x111C3, .prop = .prepend },
    .{ .lo = 0x13430, .hi = 0x1343F, .prop = .control },
    .{ .lo = 0x1BCA0, .hi = 0x1BCA3, .prop = .control },
    .{ .lo = 0x1D165, .hi = 0x1D169, .prop = .extend },
    .{ .lo = 0x1D16D, .hi = 0x1D172, .prop = .extend },
    .{ .lo = 0x1D173, .hi = 0x1D17A, .prop = .control },
    .{ .lo = 0x1D17B, .hi = 0x1D182, .prop = .extend },
    .{ .lo = 0x1D185, .hi = 0x1D18B, .prop = .extend },
    .{ .lo = 0x1D1AA, .hi = 0x1D1AD, .prop = .extend },
    .{ .lo = 0x1F1E6, .hi = 0x1F1FF, .prop = .regional_indicator },
    .{ .lo = 0x1F3FB, .hi = 0x1F3FF, .prop = .extend },
    .{ .lo = 0xE0001, .hi = 0xE0001, .prop = .control },
    .{ .lo = 0xE0020, .hi = 0xE007F, .prop = .extend },
    .{ .lo = 0xE0100, .hi = 0xE01EF, .prop = .extend },
};

const incb_ranges = [_]InCbRange{
    .{ .lo = 0x0915, .hi = 0x0939, .kind = .consonant },
    .{ .lo = 0x093C, .hi = 0x093C, .kind = .extend },
    .{ .lo = 0x094D, .hi = 0x094D, .kind = .linker },
    .{ .lo = 0x0958, .hi = 0x095F, .kind = .consonant },
    .{ .lo = 0x0978, .hi = 0x097F, .kind = .consonant },
    .{ .lo = 0x0995, .hi = 0x09B9, .kind = .consonant },
    .{ .lo = 0x09BC, .hi = 0x09BC, .kind = .extend },
    .{ .lo = 0x09CD, .hi = 0x09CD, .kind = .linker },
    .{ .lo = 0x09DC, .hi = 0x09DF, .kind = .consonant },
    .{ .lo = 0x09F0, .hi = 0x09F1, .kind = .consonant },
    .{ .lo = 0x0A95, .hi = 0x0AB9, .kind = .consonant },
    .{ .lo = 0x0ABC, .hi = 0x0ABC, .kind = .extend },
    .{ .lo = 0x0ACD, .hi = 0x0ACD, .kind = .linker },
    .{ .lo = 0x0AF9, .hi = 0x0AF9, .kind = .consonant },
    .{ .lo = 0x0B15, .hi = 0x0B39, .kind = .consonant },
    .{ .lo = 0x0B3C, .hi = 0x0B3C, .kind = .extend },
    .{ .lo = 0x0B4D, .hi = 0x0B4D, .kind = .linker },
    .{ .lo = 0x0B5C, .hi = 0x0B5D, .kind = .consonant },
    .{ .lo = 0x0B5F, .hi = 0x0B5F, .kind = .consonant },
    .{ .lo = 0x0B71, .hi = 0x0B71, .kind = .consonant },
    .{ .lo = 0x0C15, .hi = 0x0C39, .kind = .consonant },
    .{ .lo = 0x0C4D, .hi = 0x0C4D, .kind = .linker },
    .{ .lo = 0x0C58, .hi = 0x0C5A, .kind = .consonant },
    .{ .lo = 0x0D15, .hi = 0x0D3A, .kind = .consonant },
    .{ .lo = 0x0D4D, .hi = 0x0D4D, .kind = .linker },
    .{ .lo = 0x200C, .hi = 0x200D, .kind = .extend },
};

const ext_pict_ranges = [_]Range{
    .{ .lo = 0x00A9, .hi = 0x00A9 },
    .{ .lo = 0x00AE, .hi = 0x00AE },
    .{ .lo = 0x203C, .hi = 0x203C },
    .{ .lo = 0x2049, .hi = 0x2049 },
    .{ .lo = 0x2122, .hi = 0x2122 },
    .{ .lo = 0x2139, .hi = 0x2139 },
    .{ .lo = 0x2194, .hi = 0x2199 },
    .{ .lo = 0x21A9, .hi = 0x21AA },
    .{ .lo = 0x231A, .hi = 0x231B },
    .{ .lo = 0x2328, .hi = 0x2328 },
    .{ .lo = 0x23CF, .hi = 0x23CF },
    .{ .lo = 0x23E9, .hi = 0x23F3 },
    .{ .lo = 0x23F8, .hi = 0x23FA },
    .{ .lo = 0x24C2, .hi = 0x24C2 },
    .{ .lo = 0x25AA, .hi = 0x25AB },
    .{ .lo = 0x25B6, .hi = 0x25B6 },
    .{ .lo = 0x25C0, .hi = 0x25C0 },
    .{ .lo = 0x25FB, .hi = 0x25FE },
    .{ .lo = 0x2600, .hi = 0x2605 },
    .{ .lo = 0x2607, .hi = 0x2612 },
    .{ .lo = 0x2614, .hi = 0x2685 },
    .{ .lo = 0x2690, .hi = 0x2705 },
    .{ .lo = 0x2708, .hi = 0x2712 },
    .{ .lo = 0x2714, .hi = 0x2714 },
    .{ .lo = 0x2716, .hi = 0x2716 },
    .{ .lo = 0x271D, .hi = 0x271D },
    .{ .lo = 0x2721, .hi = 0x2721 },
    .{ .lo = 0x2728, .hi = 0x2728 },
    .{ .lo = 0x2733, .hi = 0x2734 },
    .{ .lo = 0x2744, .hi = 0x2744 },
    .{ .lo = 0x2747, .hi = 0x2747 },
    .{ .lo = 0x274C, .hi = 0x274C },
    .{ .lo = 0x274E, .hi = 0x274E },
    .{ .lo = 0x2753, .hi = 0x2755 },
    .{ .lo = 0x2757, .hi = 0x2757 },
    .{ .lo = 0x2763, .hi = 0x2767 },
    .{ .lo = 0x2795, .hi = 0x2797 },
    .{ .lo = 0x27A1, .hi = 0x27A1 },
    .{ .lo = 0x27B0, .hi = 0x27B0 },
    .{ .lo = 0x27BF, .hi = 0x27BF },
    .{ .lo = 0x2934, .hi = 0x2935 },
    .{ .lo = 0x2B05, .hi = 0x2B07 },
    .{ .lo = 0x2B1B, .hi = 0x2B1C },
    .{ .lo = 0x2B50, .hi = 0x2B50 },
    .{ .lo = 0x2B55, .hi = 0x2B55 },
    .{ .lo = 0x3030, .hi = 0x3030 },
    .{ .lo = 0x303D, .hi = 0x303D },
    .{ .lo = 0x3297, .hi = 0x3297 },
    .{ .lo = 0x3299, .hi = 0x3299 },
    .{ .lo = 0x1F000, .hi = 0x1F1E5 },
    .{ .lo = 0x1F200, .hi = 0x1F3FA },
    .{ .lo = 0x1F400, .hi = 0x1FAFF },
};

const emoji_pres_ranges = [_]Range{
    .{ .lo = 0x231A, .hi = 0x231B },
    .{ .lo = 0x23E9, .hi = 0x23EC },
    .{ .lo = 0x23F0, .hi = 0x23F0 },
    .{ .lo = 0x23F3, .hi = 0x23F3 },
    .{ .lo = 0x25FD, .hi = 0x25FE },
    .{ .lo = 0x2614, .hi = 0x2615 },
    .{ .lo = 0x2648, .hi = 0x2653 },
    .{ .lo = 0x267F, .hi = 0x267F },
    .{ .lo = 0x2693, .hi = 0x2693 },
    .{ .lo = 0x26A1, .hi = 0x26A1 },
    .{ .lo = 0x26AA, .hi = 0x26AB },
    .{ .lo = 0x26BD, .hi = 0x26BE },
    .{ .lo = 0x26C4, .hi = 0x26C5 },
    .{ .lo = 0x26CE, .hi = 0x26CE },
    .{ .lo = 0x26D4, .hi = 0x26D4 },
    .{ .lo = 0x26EA, .hi = 0x26EA },
    .{ .lo = 0x26F2, .hi = 0x26F3 },
    .{ .lo = 0x26F5, .hi = 0x26F5 },
    .{ .lo = 0x26FA, .hi = 0x26FA },
    .{ .lo = 0x26FD, .hi = 0x26FD },
    .{ .lo = 0x2705, .hi = 0x2705 },
    .{ .lo = 0x270A, .hi = 0x270B },
    .{ .lo = 0x2728, .hi = 0x2728 },
    .{ .lo = 0x274C, .hi = 0x274C },
    .{ .lo = 0x274E, .hi = 0x274E },
    .{ .lo = 0x2753, .hi = 0x2755 },
    .{ .lo = 0x2757, .hi = 0x2757 },
    .{ .lo = 0x2795, .hi = 0x2797 },
    .{ .lo = 0x27B0, .hi = 0x27B0 },
    .{ .lo = 0x27BF, .hi = 0x27BF },
    .{ .lo = 0x2B1B, .hi = 0x2B1C },
    .{ .lo = 0x2B50, .hi = 0x2B50 },
    .{ .lo = 0x2B55, .hi = 0x2B55 },
    .{ .lo = 0x1F004, .hi = 0x1F004 },
    .{ .lo = 0x1F0CF, .hi = 0x1F0CF },
    .{ .lo = 0x1F18E, .hi = 0x1F18E },
    .{ .lo = 0x1F191, .hi = 0x1F19A },
    .{ .lo = 0x1F1E6, .hi = 0x1F1FF },
    .{ .lo = 0x1F201, .hi = 0x1F201 },
    .{ .lo = 0x1F21A, .hi = 0x1F21A },
    .{ .lo = 0x1F22F, .hi = 0x1F22F },
    .{ .lo = 0x1F232, .hi = 0x1F236 },
    .{ .lo = 0x1F238, .hi = 0x1F23A },
    .{ .lo = 0x1F250, .hi = 0x1F251 },
    .{ .lo = 0x1F300, .hi = 0x1F320 },
    .{ .lo = 0x1F32D, .hi = 0x1F335 },
    .{ .lo = 0x1F337, .hi = 0x1F37C },
    .{ .lo = 0x1F37E, .hi = 0x1F393 },
    .{ .lo = 0x1F3A0, .hi = 0x1F3CA },
    .{ .lo = 0x1F3CF, .hi = 0x1F3D3 },
    .{ .lo = 0x1F3E0, .hi = 0x1F3F0 },
    .{ .lo = 0x1F3F4, .hi = 0x1F3F4 },
    .{ .lo = 0x1F3F8, .hi = 0x1F43E },
    .{ .lo = 0x1F440, .hi = 0x1F440 },
    .{ .lo = 0x1F442, .hi = 0x1F4FC },
    .{ .lo = 0x1F4FF, .hi = 0x1F53D },
    .{ .lo = 0x1F54B, .hi = 0x1F54E },
    .{ .lo = 0x1F550, .hi = 0x1F567 },
    .{ .lo = 0x1F57A, .hi = 0x1F57A },
    .{ .lo = 0x1F595, .hi = 0x1F596 },
    .{ .lo = 0x1F5A4, .hi = 0x1F5A4 },
    .{ .lo = 0x1F5FB, .hi = 0x1F64F },
    .{ .lo = 0x1F680, .hi = 0x1F6C5 },
    .{ .lo = 0x1F6CC, .hi = 0x1F6CC },
    .{ .lo = 0x1F6D0, .hi = 0x1F6D2 },
    .{ .lo = 0x1F6D5, .hi = 0x1F6D7 },
    .{ .lo = 0x1F6DC, .hi = 0x1F6DF },
    .{ .lo = 0x1F6EB, .hi = 0x1F6EC },
    .{ .lo = 0x1F6F4, .hi = 0x1F6FC },
    .{ .lo = 0x1F7E0, .hi = 0x1F7EB },
    .{ .lo = 0x1F7F0, .hi = 0x1F7F0 },
    .{ .lo = 0x1F90C, .hi = 0x1F93A },
    .{ .lo = 0x1F93C, .hi = 0x1F945 },
    .{ .lo = 0x1F947, .hi = 0x1F9FF },
    .{ .lo = 0x1FA70, .hi = 0x1FA7C },
    .{ .lo = 0x1FA80, .hi = 0x1FA89 },
    .{ .lo = 0x1FA8F, .hi = 0x1FAC6 },
    .{ .lo = 0x1FACE, .hi = 0x1FADC },
    .{ .lo = 0x1FADF, .hi = 0x1FAE9 },
    .{ .lo = 0x1FAF0, .hi = 0x1FAF8 },
};

comptime {
    @setEvalBranchQuota(5000);
    for (gcb_ranges, 0..) |r, i| {
        std.debug.assert(r.lo <= r.hi);
        if (i > 0) std.debug.assert(gcb_ranges[i - 1].hi < r.lo);
    }
    for (incb_ranges, 0..) |r, i| {
        std.debug.assert(r.lo <= r.hi);
        if (i > 0) std.debug.assert(incb_ranges[i - 1].hi < r.lo);
    }
    for (ext_pict_ranges, 0..) |r, i| {
        std.debug.assert(r.lo <= r.hi);
        if (i > 0) std.debug.assert(ext_pict_ranges[i - 1].hi < r.lo);
    }
    for (emoji_pres_ranges, 0..) |r, i| {
        std.debug.assert(r.lo <= r.hi);
        if (i > 0) std.debug.assert(emoji_pres_ranges[i - 1].hi < r.lo);
    }
}

fn inSortedRanges(table: []const Range, cp: u21) bool {
    var lo: usize = 0;
    var hi: usize = table.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const r = table[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

pub fn graphemeBreakProp(cp: u21) GraphemeBreakProp {
    if (cp >= 0xAC00 and cp <= 0xD7A3) {
        return if ((cp - 0xAC00) % 28 == 0) .lv else .lvt;
    }
    var lo: usize = 0;
    var hi: usize = gcb_ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const r = gcb_ranges[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else {
            return r.prop;
        }
    }
    return .other;
}

pub fn indicConjunctBreak(cp: u21) IndicConjunctBreak {
    var lo: usize = 0;
    var hi: usize = incb_ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const r = incb_ranges[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else {
            return r.kind;
        }
    }
    return if (graphemeBreakProp(cp) == .extend) .extend else .none;
}

pub fn isExtendedPictographic(cp: u21) bool {
    return inSortedRanges(&ext_pict_ranges, cp);
}

pub fn isEmojiPresentation(cp: u21) bool {
    return inSortedRanges(&emoji_pres_ranges, cp);
}

pub fn clusterPresentation(cluster_utf8: []const u8) Presentation {
    var has_vs15 = false;
    var has_vs16 = false;
    var has_zwj = false;
    var first_cp: u21 = 0;
    var pos: usize = 0;
    var cp_count: usize = 0;
    while (pos < cluster_utf8.len) {
        const d = decodeUtf8Next(cluster_utf8, pos);
        if (cp_count == 0) first_cp = d.cp;
        if (d.cp == 0xFE0E) has_vs15 = true;
        if (d.cp == 0xFE0F) has_vs16 = true;
        if (d.cp == 0x200D) has_zwj = true;
        cp_count += 1;
        pos = d.next;
    }
    if (has_vs16) return .force_emoji;
    if (has_vs15) return .force_text;
    if (isEmojiPresentation(first_cp) or (has_zwj and isExtendedPictographic(first_cp))) {
        return .default_emoji;
    }
    return .default_text;
}

pub fn isCjkIdeographOrBreakable(cp: u21) bool {
    return (cp >= 0x2E80 and cp <= 0xA4CF) or
        (cp >= 0xAC00 and cp <= 0xD7A3) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFF00 and cp <= 0xFF60) or
        (cp >= 0x1F300 and cp <= 0x1FAFF) or
        (cp >= 0x20000 and cp <= 0x323AF);
}

pub fn isWideCluster(cluster_utf8: []const u8) bool {
    if (cluster_utf8.len == 0) return false;
    const d = decodeUtf8Next(cluster_utf8, 0);
    const pres = clusterPresentation(cluster_utf8);
    if (pres == .force_emoji or pres == .default_emoji) return true;
    if (pres == .force_text) return isCjkIdeographOrBreakable(d.cp);
    return (d.cp >= 0x1100 and d.cp <= 0x115F) or
        isCjkIdeographOrBreakable(d.cp) or
        (d.cp >= 0xFE10 and d.cp <= 0xFE6F);
}

const InCbState = enum(u2) {
    none,
    after_consonant,
    after_linker,
};

const Gb11State = enum(u2) {
    none,
    ext_pict,
    after_zwj,
};

fn shouldBreakGrapheme(
    prev_prop: GraphemeBreakProp,
    curr_prop: GraphemeBreakProp,
    curr_cp: u21,
    ri_count_odd: bool,
    incb_state: InCbState,
    gb11_state: Gb11State,
) bool {
    // GB3: CR x LF
    if (prev_prop == .cr and curr_prop == .lf) return false;
    // GB4: (Control | CR | LF) ÷
    if (prev_prop == .control or prev_prop == .cr or prev_prop == .lf) return true;
    // GB5: ÷ (Control | CR | LF)
    if (curr_prop == .control or curr_prop == .cr or curr_prop == .lf) return true;

    // GB6: L x (L | V | LV | LVT)
    if (prev_prop == .l and (curr_prop == .l or curr_prop == .v or curr_prop == .lv or curr_prop == .lvt)) return false;
    // GB7: (LV | V) x (V | T)
    if ((prev_prop == .lv or prev_prop == .v) and (curr_prop == .v or curr_prop == .t)) return false;
    // GB8: (LVT | T) x T
    if ((prev_prop == .lvt or prev_prop == .t) and curr_prop == .t) return false;

    // GB9: x (Extend | ZWJ)
    if (curr_prop == .extend or curr_prop == .zwj) return false;
    // GB9a: x SpacingMark
    if (curr_prop == .spacing_mark) return false;
    // GB9b: Prepend x
    if (prev_prop == .prepend) return false;

    // GB9c: InCB=Consonant [InCB=Extend|Linker]* InCB=Linker [InCB=Extend|Linker]* x InCB=Consonant
    if (incb_state == .after_linker and indicConjunctBreak(curr_cp) == .consonant) return false;

    // GB11: ExtPict Extend* ZWJ x ExtPict
    if (gb11_state == .after_zwj and isExtendedPictographic(curr_cp)) return false;

    // GB12/13: sot (RI RI)* RI x RI
    if (prev_prop == .regional_indicator and curr_prop == .regional_indicator and ri_count_odd) return false;

    // GB999
    return true;
}

pub fn nextGraphemeEnd(text: []const u8, start: usize) usize {
    if (start >= text.len) return text.len;
    const first = decodeUtf8Next(text, start);
    var pos = first.next;
    var prev_prop = graphemeBreakProp(first.cp);
    var ri_odd = (prev_prop == .regional_indicator);
    var incb_state: InCbState = if (indicConjunctBreak(first.cp) == .consonant) .after_consonant else .none;
    var gb11_state: Gb11State = if (isExtendedPictographic(first.cp)) .ext_pict else .none;

    while (pos < text.len) {
        const d = decodeUtf8Next(text, pos);
        const curr_prop = graphemeBreakProp(d.cp);
        if (shouldBreakGrapheme(prev_prop, curr_prop, d.cp, ri_odd, incb_state, gb11_state)) {
            break;
        }

        if (curr_prop == .regional_indicator) {
            ri_odd = !ri_odd;
        } else {
            ri_odd = false;
        }

        const incb = indicConjunctBreak(d.cp);
        incb_state = switch (incb) {
            .consonant => .after_consonant,
            .linker => if (incb_state == .after_consonant or incb_state == .after_linker) .after_linker else .none,
            .extend => incb_state,
            .none => .none,
        };

        gb11_state = switch (gb11_state) {
            .none => if (isExtendedPictographic(d.cp)) .ext_pict else .none,
            .ext_pict => if (curr_prop == .zwj)
                .after_zwj
            else if (curr_prop == .extend)
                .ext_pict
            else if (isExtendedPictographic(d.cp))
                .ext_pict
            else
                .none,
            .after_zwj => if (isExtendedPictographic(d.cp)) .ext_pict else .none,
        };

        prev_prop = curr_prop;
        pos = d.next;
    }
    return pos;
}

pub const GraphemeIterator = struct {
    text: []const u8,
    pos: usize = 0,

    pub fn next(self: *GraphemeIterator) ?GraphemeSpan {
        if (self.pos >= self.text.len) return null;
        const start = self.pos;
        const end = nextGraphemeEnd(self.text, start);
        self.pos = end;
        return .{ .start = start, .end = end };
    }
};

pub fn lineBreakClass(cp: u21) LineBreakClass {
    return switch (cp) {
        0x000A => .lf,
        0x000D => .cr,
        0x000B, 0x000C, 0x2028, 0x2029 => .bk,
        0x0085 => .nl,
        0x0020, 0x0009, 0x1680, 0x2000...0x200A, 0x205F, 0x3000 => .sp,
        0x200B => .zw,
        0x2060, 0xFEFF => .wj,
        0x00A0, 0x202F, 0x2011 => .gl,
        0xFFFC => .cb,
        0x002D, 0x2010 => .hy,
        0x00AD, 0x2012...0x2014, 0x2027 => .ba,
        0x0028, 0x005B, 0x007B, 0x00AB, 0x2018, 0x201C, 0x3008, 0x300A, 0x300C, 0x300E, 0x3010, 0x3014, 0x3016, 0xFF08, 0xFF3B, 0xFF5B => .op,
        0x0029, 0x005D, 0x007D, 0x00BB, 0x2019, 0x201D, 0x3001, 0x3002, 0x3009, 0x300B, 0x300D, 0x300F, 0x3011, 0x3015, 0x3017, 0xFF09, 0xFF0C, 0xFF0E, 0xFF3D, 0xFF5D, 0xFF61, 0xFF63, 0xFF64 => .cl,
        0x0021, 0x003F, 0xFF01, 0xFF1F => .ex,
        0x002C, 0x002E, 0x003A, 0x003B, 0xFF1A, 0xFF1B => .is,
        0x002F => .sy,
        0x3005, 0x301C, 0x303B, 0x3041, 0x3043, 0x3045, 0x3047, 0x3049, 0x3063, 0x3083, 0x3085, 0x3087, 0x308E, 0x3095, 0x3096, 0x309D, 0x309E, 0x30A1, 0x30A3, 0x30A5, 0x30A7, 0x30A9, 0x30C3, 0x30E3, 0x30E5, 0x30E7, 0x30EE, 0x30F5, 0x30F6, 0x30FB, 0x30FC, 0x30FD, 0x30FE, 0xFF65, 0xFF70 => .ns,
        0x0030...0x0039, 0xFF10...0xFF19 => .nu,
        0x0024, 0x00A3, 0x00A5, 0x20AC => .pr,
        0x0025 => .po,
        else => if (isCjkIdeographOrBreakable(cp) or isEmojiPresentation(cp)) .id else .al,
    };
}

fn isHardBreakLb(lb: LineBreakClass) bool {
    return lb == .bk or lb == .cr or lb == .lf or lb == .nl;
}

fn computeBreakBefore(prev_lb: LineBreakClass, curr_lb: LineBreakClass) LineBreakKind {
    if (isHardBreakLb(prev_lb)) return .mandatory;
    if (isHardBreakLb(curr_lb) or curr_lb == .sp or curr_lb == .zw) return .none;
    if (prev_lb == .zw) return .allowed;
    if (prev_lb == .wj or curr_lb == .wj or prev_lb == .gl or curr_lb == .gl) return .none;
    if (curr_lb == .cl or curr_lb == .cp or curr_lb == .ex or curr_lb == .is or curr_lb == .sy or curr_lb == .ns) return .none;
    if (prev_lb == .op) return .none;
    if (prev_lb == .sp) return .allowed;
    if (prev_lb == .cb or curr_lb == .cb) return .allowed;
    if ((prev_lb == .hy or prev_lb == .ba) and curr_lb != .nu and curr_lb != .hy and curr_lb != .ba) return .allowed;
    if (prev_lb == .id or curr_lb == .id) return .allowed;
    return .none;
}

pub fn computeClusters(gpa: std.mem.Allocator, text: []const u8) ![]GraphemeCluster {
    if (text.len == 0) return &.{};

    var list: std.ArrayListUnmanaged(GraphemeCluster) = .empty;
    defer list.deinit(gpa);
    try list.ensureTotalCapacity(gpa, text.len);

    var it = GraphemeIterator{ .text = text };
    var prev_lb: ?LineBreakClass = null;

    while (it.next()) |span| {
        const slice = text[span.start..span.end];
        const first = decodeUtf8Next(slice, 0);
        const pres = clusterPresentation(slice);
        var lb = lineBreakClass(first.cp);
        if (pres == .force_emoji or pres == .default_emoji) {
            if (lb == .al) lb = .id;
        }
        const is_hard = isHardBreakLb(lb);
        const is_ws = !is_hard and (lb == .sp or first.cp == 0x00A0 or first.cp == 0x200B);
        const is_ph = first.cp == 0xFFFC;
        const is_cjk = isCjkIdeographOrBreakable(first.cp) and lb != .op and lb != .cl and lb != .ns and lb != .ex and lb != .is;
        const brk: LineBreakKind = if (prev_lb) |plb| computeBreakBefore(plb, lb) else .none;

        try list.append(gpa, .{
            .start = @intCast(span.start),
            .end = @intCast(span.end),
            .is_hard_break = is_hard,
            .is_whitespace = is_ws,
            .is_placeholder = is_ph,
            .is_cjk_breakable = is_cjk,
            .presentation = pres,
            .break_before = brk,
        });
        prev_lb = lb;
    }

    return list.toOwnedSlice(gpa);
}

fn collectSpans(gpa: std.mem.Allocator, text: []const u8) ![]GraphemeSpan {
    var out: std.ArrayListUnmanaged(GraphemeSpan) = .empty;
    defer out.deinit(gpa);
    var it = GraphemeIterator{ .text = text };
    while (it.next()) |s| try out.append(gpa, s);
    return out.toOwnedSlice(gpa);
}

test "UAX #29 GraphemeBreakTest core suite: diacritics, CRLF, CJK, emoji ZWJ/VS15/VS16, flags, Hangul, Devanagari, U+FFFC" {
    const gpa = std.testing.allocator;

    // 1. Combining diacritics: "e\u{0301}" (1 cluster) + multi-mark stack
    {
        const s = "a" ++ "\u{0301}\u{0327}" ++ "b";
        const spans = try collectSpans(gpa, s);
        defer gpa.free(spans);
        try std.testing.expectEqual(@as(usize, 2), spans.len);
        try std.testing.expectEqualStrings("a\u{0301}\u{0327}", s[spans[0].start..spans[0].end]);
        try std.testing.expectEqualStrings("b", s[spans[1].start..spans[1].end]);
    }

    // 2. GB3 CRLF single cluster vs LF+CR two clusters
    {
        const crlf = "x\r\ny";
        const s1 = try collectSpans(gpa, crlf);
        defer gpa.free(s1);
        try std.testing.expectEqual(@as(usize, 3), s1.len);
        try std.testing.expectEqualStrings("\r\n", crlf[s1[1].start..s1[1].end]);

        const lfcr = "x\n\ry";
        const s2 = try collectSpans(gpa, lfcr);
        defer gpa.free(s2);
        try std.testing.expectEqual(@as(usize, 4), s2.len);
    }

    // 3. CJK & U+FFFC
    {
        const s = "中\u{FFFC}文";
        const clusters = try computeClusters(gpa, s);
        defer gpa.free(clusters);
        try std.testing.expectEqual(@as(usize, 3), clusters.len);
        try std.testing.expect(clusters[0].is_cjk_breakable);
        try std.testing.expect(clusters[1].is_placeholder);
        try std.testing.expectEqual(LineBreakKind.allowed, clusters[1].break_before);
        try std.testing.expectEqual(LineBreakKind.allowed, clusters[2].break_before);
    }

    // 4. Emoji skin tone, VS15/VS16 presentation, and multi-person ZWJ sequences
    {
        const s = "👍🏽❤️❤︎👩‍👩‍👧‍👦👩🏽‍🚀";
        const clusters = try computeClusters(gpa, s);
        defer gpa.free(clusters);
        try std.testing.expectEqual(@as(usize, 5), clusters.len);
        try std.testing.expectEqualStrings("👍🏽", s[clusters[0].start..clusters[0].end]);
        try std.testing.expectEqual(Presentation.default_emoji, clusters[0].presentation);
        try std.testing.expectEqualStrings("❤️", s[clusters[1].start..clusters[1].end]);
        try std.testing.expectEqual(Presentation.force_emoji, clusters[1].presentation);
        try std.testing.expectEqualStrings("❤︎", s[clusters[2].start..clusters[2].end]);
        try std.testing.expectEqual(Presentation.force_text, clusters[2].presentation);
        try std.testing.expect(!isWideCluster(s[clusters[2].start..clusters[2].end]));
        try std.testing.expectEqualStrings("👩‍👩‍👧‍👦", s[clusters[3].start..clusters[3].end]);
        try std.testing.expectEqualStrings("👩🏽‍🚀", s[clusters[4].start..clusters[4].end]);
    }

    // 5. Regional indicator flag pairs
    {
        const flags = "🇺🇸🇯🇵🇺🇸";
        const s1 = try collectSpans(gpa, flags);
        defer gpa.free(s1);
        try std.testing.expectEqual(@as(usize, 3), s1.len);
        try std.testing.expectEqualStrings("🇺🇸", flags[s1[0].start..s1[0].end]);
        try std.testing.expectEqualStrings("🇯🇵", flags[s1[1].start..s1[1].end]);
        try std.testing.expectEqualStrings("🇺🇸", flags[s1[2].start..s1[2].end]);

        const odd_ri = "🇺🇸🇺";
        const s2 = try collectSpans(gpa, odd_ri);
        defer gpa.free(s2);
        try std.testing.expectEqual(@as(usize, 2), s2.len);
    }

    // 6. Hangul Jamo L+V+T and LV+T
    {
        const jamo = "\u{1100}\u{1161}\u{11A8}\u{AC00}\u{11A8}";
        const s = try collectSpans(gpa, jamo);
        defer gpa.free(s);
        try std.testing.expectEqual(@as(usize, 2), s.len);
        try std.testing.expectEqualStrings("\u{1100}\u{1161}\u{11A8}", jamo[s[0].start..s[0].end]);
        try std.testing.expectEqualStrings("\u{AC00}\u{11A8}", jamo[s[1].start..s[1].end]);
    }

    // 7. Devanagari conjunct clusters (GB9c: Consonant [Extend]* Virama [Extend]* Consonant)
    {
        const dev1 = "\u{0915}\u{094D}\u{0937}"; // क्ष
        const s1 = try collectSpans(gpa, dev1);
        defer gpa.free(s1);
        try std.testing.expectEqual(@as(usize, 1), s1.len);

        const dev2 = "\u{0915}\u{093C}\u{094D}\u{200D}\u{0937}"; // क़् + ZWJ + ष
        const s2 = try collectSpans(gpa, dev2);
        defer gpa.free(s2);
        try std.testing.expectEqual(@as(usize, 1), s2.len);

        const dev_no_virama = "\u{0915}\u{093C}\u{0937}";
        const s3 = try collectSpans(gpa, dev_no_virama);
        defer gpa.free(s3);
        try std.testing.expectEqual(@as(usize, 2), s3.len);
    }
}

test "UAX #14 line break rules & FailingAllocator OOM sweep" {
    const gpa = std.testing.allocator;

    // CJK Kinsoku, NBSP, hyphen vs negative number, ZWSP
    const s = "「你好。」foo-bar -5 a\u{00A0}b c\u{200B}d";
    const clusters = try computeClusters(gpa, s);
    defer gpa.free(clusters);

    // Find specific cluster indices by byte slice
    var seen_kinsoku_period = false;
    var seen_after_hyphen_b = false;
    var seen_after_minus_5 = false;
    var seen_nbsp_b = false;
    var seen_zwsp_d = false;
    for (clusters, 0..) |c, idx| {
        const sub = s[c.start..c.end];
        if (std.mem.eql(u8, sub, "。")) {
            try std.testing.expectEqual(LineBreakKind.none, c.break_before);
            seen_kinsoku_period = true;
        } else if (std.mem.eql(u8, sub, "b") and idx > 0 and std.mem.eql(u8, s[clusters[idx - 1].start..clusters[idx - 1].end], "-")) {
            try std.testing.expectEqual(LineBreakKind.allowed, c.break_before);
            seen_after_hyphen_b = true;
        } else if (std.mem.eql(u8, sub, "5")) {
            try std.testing.expectEqual(LineBreakKind.none, c.break_before);
            seen_after_minus_5 = true;
        } else if (std.mem.eql(u8, sub, "b") and idx > 0 and std.mem.eql(u8, s[clusters[idx - 1].start..clusters[idx - 1].end], "\u{00A0}")) {
            try std.testing.expectEqual(LineBreakKind.none, c.break_before);
            seen_nbsp_b = true;
        } else if (std.mem.eql(u8, sub, "d")) {
            try std.testing.expectEqual(LineBreakKind.allowed, c.break_before);
            seen_zwsp_d = true;
        }
    }
    try std.testing.expect(seen_kinsoku_period and seen_after_hyphen_b and seen_after_minus_5 and seen_nbsp_b and seen_zwsp_d);

    // FailingAllocator OOM sweep
    var fail_idx: usize = 0;
    while (fail_idx < 64) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        if (computeClusters(failing.allocator(), s)) |res| {
            failing.allocator().free(res);
            break;
        } else |_| {}
    }
}
