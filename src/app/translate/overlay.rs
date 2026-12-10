// SPDX-License-Identifier: GPL-3.0-only

//! Overlay that draws each translation over the text it translates.
//!
//! Positions and font sizes are worked out at draw time from the real
//! widget size, with the same frame-to-screen mapping as the preview and
//! the QR overlay, so the boxes follow rotation, mirror, zoom and the
//! fit/fill animation. Each translation sits on a translucent dark card
//! (30 %) the size of the original text, white with a dark shadow; text that needs more
//! room grows the card downwards, and cards are pushed apart so none
//! covers another.

use super::TranslatedBlock;
use super::layout::{self, Rect};
use crate::app::preview_geometry::BarInsets;
use crate::app::qr_overlay::{calculate_video_bounds, region_to_screen};
use crate::app::state::Message;
use crate::backends::camera::types::SensorRotation;
use cosmic::iced::advanced::widget::Tree;
use cosmic::iced::advanced::{Layout, Widget, layout as iced_layout, mouse, renderer};
use cosmic::iced::{Border, Color, Element, Length, Pixels, Point, Rectangle, Size, alignment};
use cosmic::{Renderer, Theme};
use iced_core::text::{self as iced_text, Text as IcedText};

/// Inner padding of a card, pixels.
const PADDING: f32 = 5.0;
/// Smallest readable font size, pixels.
const MIN_FONT: f32 = 12.0;
/// Largest font size, pixels.
const MAX_FONT: f32 = 44.0;
/// Narrowest card, pixels.
const MIN_WIDTH: f32 = 64.0;
/// Space kept between cards, pixels.
const GAP: f32 = 3.0;
/// Line height relative to the font size; layout::fit_font_size assumes it.
const LINE_HEIGHT: f32 = 1.25;

const CARD: Color = Color::from_rgba(0.0, 0.0, 0.0, 0.30);
const CARD_EDGE: Color = Color::from_rgba(1.0, 1.0, 1.0, 0.14);
const TEXT: Color = Color::from_rgb(0.97, 0.97, 0.95);
const TEXT_SHADOW: Color = Color::from_rgba(0.0, 0.0, 0.0, 0.85);

pub struct TranslationOverlay {
    blocks: Vec<TranslatedBlock>,
    frame_width: u32,
    frame_height: u32,
    cover_blend: f32,
    insets: BarInsets,
    rotation: SensorRotation,
    mirrored: bool,
    residual_zoom: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn translation_overlay<'a>(
    blocks: &[TranslatedBlock],
    frame_width: u32,
    frame_height: u32,
    cover_blend: f32,
    insets: BarInsets,
    rotation: SensorRotation,
    mirrored: bool,
    residual_zoom: f32,
) -> Element<'a, Message, Theme, Renderer> {
    Element::new(TranslationOverlay {
        blocks: blocks.to_vec(),
        frame_width,
        frame_height,
        cover_blend,
        insets,
        rotation,
        mirrored,
        residual_zoom,
    })
}

/// A card ready to draw: box in widget pixels and the font size.
struct Card<'a> {
    rect: Rect,
    size: f32,
    text: &'a str,
}

impl TranslationOverlay {
    fn cards(&self, bounds: Size) -> Vec<Card<'_>> {
        let (offset_x, offset_y, video_width, video_height) = calculate_video_bounds(
            bounds.width,
            bounds.height,
            self.frame_width,
            self.frame_height,
            self.cover_blend,
            self.insets,
            self.rotation,
        );
        let mut cards: Vec<Card<'_>> = self
            .blocks
            .iter()
            .map(|block| {
                let (x, y, w, h) = region_to_screen(
                    &block.region,
                    offset_x,
                    offset_y,
                    video_width,
                    video_height,
                    self.rotation,
                    self.mirrored,
                    self.residual_zoom,
                );
                // a little air around the original text
                let (mut x, mut y, mut w, mut h) = (x - 2.0, y - 2.0, w + 4.0, h + 4.0);
                if w < MIN_WIDTH {
                    x -= (MIN_WIDTH - w) / 2.0;
                    w = MIN_WIDTH;
                }
                // never larger than the text it replaces looked
                let original_line = h / block.lines.max(1) as f32;
                let max = (original_line * 0.95).clamp(MIN_FONT, MAX_FONT);
                let (iw, ih) = (w - 2.0 * PADDING, h - 2.0 * PADDING);
                let size = layout::fit_font_size(&block.translated, iw, ih, MIN_FONT, max);
                // the translation may need more lines than the original had
                let per_line = (iw / (0.52 * size)).floor().max(1.0) as usize;
                let need = layout::wrapped_lines(&block.translated, per_line) as f32
                    * LINE_HEIGHT
                    * size
                    + 2.0 * PADDING;
                if need > h {
                    h = need;
                }
                // keep the card on screen
                x = x.clamp(0.0, (bounds.width - w).max(0.0));
                y = y.max(0.0);
                Card {
                    rect: Rect {
                        x,
                        y,
                        width: w,
                        height: h,
                    },
                    size,
                    text: &block.translated,
                }
            })
            .collect();
        let rects: Vec<Rect> = cards.iter().map(|c| c.rect).collect();
        for (card, rect) in cards.iter_mut().zip(layout::resolve_overlaps(&rects, GAP)) {
            card.rect = rect;
        }
        cards
    }
}

impl Widget<Message, Theme, Renderer> for TranslationOverlay {
    fn size(&self) -> Size<Length> {
        Size::new(Length::Fill, Length::Fill)
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        limits: &iced_layout::Limits,
    ) -> iced_layout::Node {
        iced_layout::Node::new(limits.max())
    }

    fn draw(
        &self,
        _tree: &Tree,
        renderer: &mut Renderer,
        _theme: &Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
        use cosmic::iced::advanced::Renderer as _;
        use iced_text::Renderer as _;

        let bounds = layout.bounds();
        for card in self.cards(bounds.size()) {
            let rect = Rectangle {
                x: bounds.x + card.rect.x,
                y: bounds.y + card.rect.y,
                width: card.rect.width,
                height: card.rect.height,
            };
            renderer.fill_quad(
                renderer::Quad {
                    bounds: rect,
                    border: Border {
                        color: CARD_EDGE,
                        width: 1.0,
                        radius: 6.0.into(),
                    },
                    shadow: Default::default(),
                    snap: true,
                },
                CARD,
            );
            let inner = Rectangle {
                x: rect.x + PADDING,
                y: rect.y + PADDING,
                width: (rect.width - 2.0 * PADDING).max(1.0),
                height: (rect.height - 2.0 * PADDING).max(1.0),
            };
            let text = IcedText {
                content: card.text.to_string(),
                bounds: inner.size(),
                size: Pixels(card.size),
                line_height: iced_text::LineHeight::Relative(LINE_HEIGHT),
                font: cosmic::font::default(),
                align_x: iced_text::Alignment::Left,
                align_y: alignment::Vertical::Top,
                shaping: iced_text::Shaping::Advanced,
                wrapping: iced_text::Wrapping::WordOrGlyph,
                ellipsize: iced_text::Ellipsize::default(),
            };
            // the card lets the picture through: a dark shadow keeps the
            // text readable on light backgrounds
            let shadow = (card.size / 14.0).max(1.0);
            renderer.fill_text(
                text.clone(),
                Point::new(inner.x + shadow, inner.y + shadow),
                TEXT_SHADOW,
                bounds,
            );
            renderer.fill_text(text, Point::new(inner.x, inner.y), TEXT, bounds);
        }
    }
}
