//! Top-level canvas facade wiring concrete backend hooks into the backend-agnostic
//! IR builders in `core/ir.zig`.
//!
//! All immutable handles (`DisplayList`, `Path`, `Texture`, `Paragraph`) are direct
//! re-exports of `core/ir.zig`, keeping the dependency graph strictly acyclic.

const std = @import("std");
const build_options = @import("build_options");
const geom = @import("core/geom.zig");
const ir = @import("core/ir.zig");
const text_font = @import("text/font.zig");

const active_hooks: *const ir.CanvasHooks = switch (build_options.backend) {
    .impeller => &@import("backends/impeller/engine.zig").canvas_hooks,
    .native, .headless => &text_font.canvas_hooks,
};

const ActiveBuilders = ir.BoundBuilders(active_hooks, build_options.backend != .headless);

pub const NativeReleaseFn = ir.NativeReleaseFn;
pub const NativeHitTestFn = ir.NativeHitTestFn;
pub const CanvasHooks = ir.CanvasHooks;
pub const noop_hooks = ir.noop_hooks;

pub const ExternalTextureCommand = ir.ExternalTextureCommand;
pub const BoxShadow = ir.BoxShadow;
pub const FontWeight = ir.FontWeight;
pub const FontStyle = ir.FontStyle;
pub const TextDirection = ir.TextDirection;
pub const TextAlign = ir.TextAlign;
pub const TextDecorationLines = ir.TextDecorationLines;
pub const TextDecorationStyle = ir.TextDecorationStyle;
pub const FontVariation = ir.FontVariation;
pub const PlaceholderAlignment = ir.PlaceholderAlignment;
pub const InlinePlaceholder = ir.InlinePlaceholder;
pub const ParagraphStyle = ir.ParagraphStyle;
pub const TextStyle = ir.TextStyle;
pub const LineMetric = ir.LineMetric;
pub const ParagraphMetrics = ir.ParagraphMetrics;
pub const ClusterRecord = ir.ClusterRecord;
pub const CaretAffinity = ir.CaretAffinity;
pub const TextPosition = ir.TextPosition;
pub const CaretMetrics = ir.CaretMetrics;
pub const BoxHeightStyle = ir.BoxHeightStyle;
pub const TextBox = ir.TextBox;
pub const PlaceholderBox = ir.PlaceholderBox;
pub const SpanOp = ir.SpanOp;
pub const Paragraph = ir.Paragraph;
pub const PathOp = ir.PathOp;
pub const FlattenedSubpath = ir.FlattenedSubpath;
pub const refinePathBounds = ir.refinePathBounds;
pub const flattenPathOps = ir.flattenPathOps;
pub const buildDashedPathOps = ir.buildDashedPathOps;
pub const Path = ir.Path;
pub const TextureUsage = ir.TextureUsage;
pub const Texture = ir.Texture;
pub const RecordedGradient = ir.RecordedGradient;
pub const RecordedOp = ir.RecordedOp;
pub const DisplayList = ir.DisplayList;

pub const FontContext = ActiveBuilders.FontContext;
pub const ParagraphBuilder = ActiveBuilders.ParagraphBuilder;
pub const PathBuilder = ActiveBuilders.PathBuilder;
pub const Recorder = ActiveBuilders.Recorder;

test "Recorder, Paragraph UTF-8 wrapping + hit-test, and nested DisplayList refcounting" {
    const gpa = std.testing.allocator;

    var fonts = FontContext.init(gpa);
    defer fonts.deinit();

    var pb = ParagraphBuilder.init(&fonts);
    defer pb.deinit();
    try pb.pushStyle(.{ .family = "Inter", .size = 16, .weight = .w600 });
    try pb.addText("Hello 跨平台渲染");
    pb.popStyle();

    var para = try pb.build(80);
    defer para.release();
    const pm = para.metrics();
    try std.testing.expect(pm.line_count >= 2);
    try std.testing.expect(pm.max_intrinsic_width > 80);
    try std.testing.expectEqual(@as(usize, 0), para.hitTestByteOnLine(0, -5));
    try std.testing.expect(para.hitTestByteOnLine(0, 40) > 0);

    var child_rec = Recorder.init(gpa, .{ .x = 0, .y = 0, .w = 100, .h = 50 });
    defer child_rec.deinit();
    try child_rec.fillRoundedRect(.{ .x = 0, .y = 0, .w = 100, .h = 50 }, geom.CornerRadii.all(8), geom.Color.hex(0x2563EB));
    try child_rec.drawParagraph(para, .{ .x = 8, .y = 8 });
    var child_dl = try child_rec.finish();

    var parent_rec = Recorder.init(gpa, .{ .x = 0, .y = 0, .w = 200, .h = 200 });
    defer parent_rec.deinit();
    try parent_rec.save();
    try parent_rec.drawDisplayList(child_dl, .{ .x = 12, .y = 16 }, 0.9);
    // Drop local child_dl reference early: parent_dl must keep it alive until parent_dl releases.
    child_dl.release();
    try parent_rec.restore();

    var parent_dl = try parent_rec.finish();
    defer parent_dl.release();
    try std.testing.expectEqual(@as(usize, 3), parent_dl.opCount());
}
