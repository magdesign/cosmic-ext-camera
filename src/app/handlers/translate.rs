// SPDX-License-Identifier: GPL-3.0-only

//! Camera translation handlers: turning it on and off, the connection to
//! magi's translate engine, one translation pass per frame at a time, and
//! the target language.

use crate::app::state::{AppModel, Message, TranslateStatus};
use crate::app::translate::{self, Outcome};
use cosmic::Task;
use std::sync::Arc;
use std::time::Instant;
use tracing::{info, warn};

impl AppModel {
    /// Drop running passes and what is shown; the next frame is read anew.
    pub(crate) fn invalidate_translation(&mut self) {
        self.translate_scheduler.invalidate();
        self.translate_engine.forget_frame();
        self.translate_blocks.clear();
        self.translate_blocks_at = None;
    }

    /// Start a pass on this frame when translation is on, connected, not
    /// paused, and no other pass is running.
    pub(crate) fn start_translation(
        &mut self,
        frame: &Arc<crate::backends::camera::types::CameraFrame>,
        frame_rotation: crate::backends::camera::types::SensorRotation,
    ) -> Task<cosmic::Action<Message>> {
        if !self.translate_enabled
            || self.translate_show_original
            || !self.qr_detection_allowed()
            || !self.translate_engine.has_backend()
            || self.config.translate_target_language.is_empty()
        {
            return Task::none();
        }
        let Some(generation) = self.translate_scheduler.try_start(Instant::now()) else {
            return Task::none();
        };
        // the orientation the preview shows the frame in, without mirror
        let rotation = self.preview_adjusted_rotation(frame_rotation, self.should_mirror_preview());
        let engine = Arc::clone(&self.translate_engine);
        let frame = Arc::clone(frame);
        let target = self.config.translate_target_language.clone();
        Task::perform(
            translate::process(engine, frame, rotation, target),
            move |outcome| {
                cosmic::Action::App(Message::TranslateUpdated {
                    generation,
                    outcome,
                })
            },
        )
    }

    pub(crate) fn handle_toggle_translate(&mut self) -> Task<cosmic::Action<Message>> {
        self.translate_enabled = !self.translate_enabled;
        self.translate_show_original = false;
        self.invalidate_translation();
        info!(enabled = self.translate_enabled, "Camera translation toggled");
        if !self.translate_enabled {
            self.translate_status = TranslateStatus::Off;
            return Task::none();
        }
        if self.translate_engine.has_backend() && !self.translate_languages.is_empty() {
            self.translate_status = TranslateStatus::Ready;
            // the engine may have exited while unused: start it, which
            // also loads the models again
            let engine = Arc::clone(&self.translate_engine);
            return Task::perform(translate::connect(engine), |result| {
                cosmic::Action::App(Message::TranslateConnected(result))
            });
        }
        self.translate_status = TranslateStatus::Connecting;
        let engine = Arc::clone(&self.translate_engine);
        Task::perform(translate::connect(engine), |result| {
            cosmic::Action::App(Message::TranslateConnected(result))
        })
    }

    pub(crate) fn handle_translate_connected(
        &mut self,
        result: Result<Vec<translate::magi::Language>, String>,
    ) -> Task<cosmic::Action<Message>> {
        let languages = match result {
            // the target menu offers what something can be translated into
            Ok(all) => all
                .iter()
                .filter(|l| all.iter().any(|s| s.targets.contains(&l.code)))
                .cloned()
                .collect::<Vec<_>>(),
            Err(e) => {
                warn!(error = %e, "Translate engine unavailable");
                if self.translate_enabled {
                    self.translate_status = TranslateStatus::Error(e);
                }
                return Task::none();
            }
        };
        if languages.is_empty() {
            if self.translate_enabled {
                self.translate_status =
                    TranslateStatus::Error("No translation models installed".into());
            }
            return Task::none();
        }
        info!(count = languages.len(), "Translate engine connected");
        self.translate_language_names = languages.iter().map(|l| l.name.clone()).collect();
        let target = &self.config.translate_target_language;
        if !languages.iter().any(|l| &l.code == target) {
            let wanted = system_language();
            let code = languages
                .iter()
                .find(|l| l.code == wanted)
                .or_else(|| languages.iter().find(|l| l.code == "en"))
                .unwrap_or(&languages[0])
                .code
                .clone();
            info!(target = %code, "Translation target language");
            self.config.translate_target_language = code;
            self.persist_config_async();
        }
        self.translate_languages = languages;
        if self.translate_enabled {
            self.translate_status = TranslateStatus::Ready;
            self.translate_engine.forget_frame();
        }
        self.warm_translation()
    }

    /// Load the models into the target language in the background.
    fn warm_translation(&self) -> Task<cosmic::Action<Message>> {
        let engine = Arc::clone(&self.translate_engine);
        let target = self.config.translate_target_language.clone();
        // nothing waits for it: a translation before it is done only
        // takes longer
        std::thread::spawn(move || engine.warm(&target));
        Task::none()
    }

    pub(crate) fn handle_translate_updated(
        &mut self,
        generation: u64,
        outcome: Outcome,
    ) -> Task<cosmic::Action<Message>> {
        let now = Instant::now();
        if !self.translate_scheduler.finish(generation, now)
            || !self.translate_enabled
            || self.translate_show_original
        {
            return Task::none();
        }
        match outcome {
            Outcome::Unchanged => {}
            Outcome::Blocks { blocks, error } => {
                self.translate_status = match error {
                    Some(e) => TranslateStatus::Error(e),
                    None => TranslateStatus::Ready,
                };
                if !blocks.is_empty() {
                    self.translate_blocks = blocks;
                    self.translate_blocks_at = Some(now);
                } else if self
                    .translate_blocks_at
                    .is_none_or(|at| now.duration_since(at) >= translate::KEEP_EMPTY)
                {
                    // no text any more: clear, but not on a single empty
                    // frame (motion blur, autofocus)
                    self.translate_blocks.clear();
                    self.translate_blocks_at = None;
                }
            }
            Outcome::Failed(e) => {
                warn!(error = %e, "Translation pass failed");
                self.translate_status = TranslateStatus::Error(e);
            }
        }
        Task::none()
    }

    pub(crate) fn handle_translate_target_selected(
        &mut self,
        index: usize,
    ) -> Task<cosmic::Action<Message>> {
        let Some(language) = self.translate_languages.get(index) else {
            return Task::none();
        };
        if language.code == self.config.translate_target_language {
            return Task::none();
        }
        info!(target = %language.code, "Translation target language");
        self.config.translate_target_language = language.code.clone();
        self.persist_config_async();
        // what is shown is in the old language
        self.invalidate_translation();
        if matches!(self.translate_status, TranslateStatus::Error(_))
            && self.translate_engine.has_backend()
        {
            self.translate_status = TranslateStatus::Ready;
        }
        self.warm_translation()
    }

    pub(crate) fn handle_toggle_translate_original(&mut self) -> Task<cosmic::Action<Message>> {
        self.translate_show_original = !self.translate_show_original;
        // passes are paused while the original is shown; read anew after
        self.translate_scheduler.invalidate();
        self.translate_engine.forget_frame();
        Task::none()
    }

    /// Index of the target language in translate_languages.
    pub(crate) fn translate_target_index(&self) -> Option<usize> {
        self.translate_languages
            .iter()
            .position(|l| l.code == self.config.translate_target_language)
    }
}

/// Two-letter code of the user's language from the locale, e.g. "fi".
fn system_language() -> String {
    ["LC_ALL", "LC_MESSAGES", "LANG"]
        .iter()
        .filter_map(|v| std::env::var(v).ok())
        .find(|v| !v.is_empty() && v != "C" && v != "POSIX")
        .map(|v| v.chars().take_while(|c| c.is_ascii_alphabetic()).collect())
        .unwrap_or_default()
}
