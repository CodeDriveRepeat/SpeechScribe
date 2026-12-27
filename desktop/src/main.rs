#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use eframe::egui;
use std::{
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Command, Stdio},
    sync::mpsc,
    thread,
    time::Duration,
};

enum Event {
    Log(String),
    Done(bool),
}

struct SpeechScribe {
    tab: usize,
    engine: String,
    input: String,
    reference: String,
    output: String,
    text: String,
    voice_task: usize,
    model: String,
    device: String,
    whisper_cpp_model: String,
    whisper_cpp_binary: String,
    diarize: bool,
    language: String,
    target: String,
    summary: bool,
    config: String,
    checkpoint: String,
    epochs: u32,
    log: String,
    status: String,
    events: Option<mpsc::Receiver<Event>>,
    cancel: Option<mpsc::Sender<()>>,
    worker: Option<thread::JoinHandle<()>>,
    transcript: Option<serde_json::Value>,
    transcript_path: String,
    platform_engine: String,
    capture_format: String,
    audio_device: String,
    duration: u32,
    meeting: String,
    caption_server: Option<std::process::Child>,
}

impl Default for SpeechScribe {
    fn default() -> Self {
        Self {
            tab: 0,
            engine: "speechscribe".into(),
            input: String::new(),
            reference: String::new(),
            output: String::new(),
            text: String::new(),
            voice_task: 0,
            model: "small".into(),
            device: "cpu".into(),
            whisper_cpp_model: String::new(),
            whisper_cpp_binary: "whisper-cli".into(),
            diarize: false,
            language: "en".into(),
            target: String::new(),
            summary: false,
            config: String::new(),
            checkpoint: String::new(),
            epochs: 1,
            log: String::new(),
            status: "Ready".into(),
            events: None,
            cancel: None,
            worker: None,
            transcript: None,
            transcript_path: String::new(),
            platform_engine: "speechscribe-platform".into(),
            capture_format: if cfg!(target_os = "windows") {
                "dshow"
            } else if cfg!(target_os = "macos") {
                "avfoundation"
            } else {
                "pulse"
            }
            .into(),
            audio_device: String::new(),
            duration: 60,
            meeting: "teams".into(),
            caption_server: None,
        }
    }
}

fn path_field(ui: &mut egui::Ui, label: &str, value: &mut String, folder: bool, save: bool) {
    let label = ui.label(label);
    ui.horizontal(|ui| {
        ui.add(egui::TextEdit::singleline(value).desired_width(f32::INFINITY))
            .labelled_by(label.id);
        if ui.button("Browse").clicked() {
            let dialog = rfd::FileDialog::new();
            let result = if folder {
                dialog.pick_folder()
            } else if save {
                dialog.save_file()
            } else {
                dialog.pick_file()
            };
            if let Some(path) = result {
                *value = path.to_string_lossy().into_owned();
            }
        }
    });
}

impl SpeechScribe {
    fn arguments(&self) -> Result<Vec<String>, String> {
        let mut args = match self.tab {
            0 => {
                if self.input.is_empty() || self.output.is_empty() {
                    return Err("Choose an input recording and output folder".into());
                }
                let mut args = vec![
                    "transcribe".into(),
                    self.input.clone(),
                    "--output-dir".into(),
                    self.output.clone(),
                    "--model".into(),
                    self.model.clone(),
                    "--device".into(),
                    self.device.clone(),
                    "--formats".into(),
                    "txt".into(),
                    "--formats".into(),
                    "srt".into(),
                    "--formats".into(),
                    "json".into(),
                ];
                if self.device == "vulkan" {
                    if self.diarize {
                        return Err("Vulkan supports Whisper transcription; turn off VibeVoice speaker labels".into());
                    }
                    if self.whisper_cpp_model.is_empty() || self.whisper_cpp_binary.is_empty() {
                        return Err(
                            "Choose a GGML model and Vulkan-enabled whisper-cli executable".into(),
                        );
                    }
                    args.extend([
                        "--whisper-cpp-model".into(),
                        self.whisper_cpp_model.clone(),
                        "--whisper-cpp-binary".into(),
                        self.whisper_cpp_binary.clone(),
                    ]);
                }
                if self.diarize {
                    args.push("--diarize".into());
                    args.extend(["--language".into(), self.language.clone()]);
                }
                if !self.target.trim().is_empty() {
                    args.extend(["--target-language".into(), self.target.trim().into()]);
                }
                if self.summary {
                    args.push("--summarize".into());
                }
                args
            }
            1 => {
                if self.output.is_empty() {
                    return Err("Choose an output WAV file".into());
                }
                match self.voice_task {
                    0 if !self.text.trim().is_empty() => vec!["speak".into(), self.text.clone()],
                    1 if !self.reference.is_empty() && !self.text.trim().is_empty() => vec![
                        "clone-voice".into(),
                        self.reference.clone(),
                        self.text.clone(),
                    ],
                    2 if !self.input.is_empty() && !self.reference.is_empty() => vec![
                        "convert-voice".into(),
                        self.input.clone(),
                        self.reference.clone(),
                    ],
                    _ => {
                        return Err(
                            "Provide the text and reference recordings required by this voice task"
                                .into(),
                        );
                    }
                }
            }
            2 => {
                if [&self.input, &self.output, &self.config, &self.checkpoint]
                    .iter()
                    .any(|p| p.is_empty())
                {
                    return Err(
                        "Choose a dataset, pretrained config, checkpoint and empty output folder"
                            .into(),
                    );
                }
                vec![
                    "fine-tune-voice".into(),
                    self.input.clone(),
                    "--config-path".into(),
                    self.config.clone(),
                    "--checkpoint".into(),
                    self.checkpoint.clone(),
                    "--epochs".into(),
                    self.epochs.to_string(),
                ]
            }
            4 => {
                if self.audio_device.is_empty() || self.output.is_empty() {
                    return Err("Choose an audio device and transcript output folder".into());
                }
                vec![
                    "process".into(),
                    "local_live_captions".into(),
                    self.meeting.clone(),
                    "--audio-device".into(),
                    self.audio_device.clone(),
                    "--capture-format".into(),
                    self.capture_format.clone(),
                    "--duration".into(),
                    self.duration.to_string(),
                    "--output-dir".into(),
                    self.output.clone(),
                    "--live-captions".into(),
                    "ws://127.0.0.1:8765".into(),
                ]
            }
            _ => return Err("Select a processing task".into()),
        };
        if self.tab == 1 || self.tab == 2 {
            args.extend(["--output".into(), self.output.clone()]);
        }
        Ok(args)
    }

    fn start(&mut self) {
        let args = match self.arguments() {
            Ok(args) => args,
            Err(error) => {
                self.status = error;
                return;
            }
        };
        let executable = if self.tab == 4 {
            self.platform_engine.clone()
        } else {
            self.engine.clone()
        };
        let (sender, receiver) = mpsc::channel();
        let (cancel, canceled) = mpsc::channel();
        self.events = Some(receiver);
        self.cancel = Some(cancel);
        self.log.clear();
        self.status = "Processing…".into();
        self.worker = Some(thread::spawn(move || {
            let mut command = Command::new(executable);
            command
                .args(args)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                command.process_group(0);
            }
            let mut child = match command.spawn() {
                Ok(child) => child,
                Err(error) => {
                    let _ =
                        sender.send(Event::Log(format!("Could not start SpeechScribe: {error}")));
                    let _ = sender.send(Event::Done(false));
                    return;
                }
            };
            let mut readers = Vec::new();
            for pipe in [
                child
                    .stdout
                    .take()
                    .map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
                child
                    .stderr
                    .take()
                    .map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
            ]
            .into_iter()
            .flatten()
            {
                let output = sender.clone();
                readers.push(thread::spawn(move || {
                    for line in BufReader::new(pipe).lines() {
                        match line {
                            Ok(line) => {
                                let _ = output.send(Event::Log(line));
                            }
                            Err(_) => break,
                        }
                    }
                }));
            }
            let success = loop {
                if canceled.try_recv().is_ok() {
                    #[cfg(unix)]
                    {
                        let _ = Command::new("kill")
                            .args(["-INT", "--", &format!("-{}", child.id())])
                            .status();
                    }
                    #[cfg(windows)]
                    {
                        let _ = Command::new("taskkill")
                            .args(["/PID", &child.id().to_string(), "/T", "/F"])
                            .status();
                    }
                    for _ in 0..30 {
                        if child.try_wait().ok().flatten().is_some() {
                            break;
                        }
                        thread::sleep(Duration::from_millis(100));
                    }
                    if child.try_wait().ok().flatten().is_none() {
                        let _ = child.kill();
                    }
                    let _ = child.wait();
                    break false;
                }
                match child.try_wait() {
                    Ok(Some(status)) => break status.success(),
                    Ok(None) => thread::sleep(Duration::from_millis(100)),
                    Err(error) => {
                        let _ = sender.send(Event::Log(error.to_string()));
                        let _ = child.kill();
                        let _ = child.wait();
                        break false;
                    }
                }
            };
            for reader in readers {
                let _ = reader.join();
            }
            let _ = sender.send(Event::Done(success));
        }));
    }

    fn review(&mut self, ui: &mut egui::Ui) {
        path_field(
            ui,
            "Transcript JSON",
            &mut self.transcript_path,
            false,
            false,
        );
        if ui.button("Load transcript").clicked() {
            let load = || -> Result<serde_json::Value, String> {
                let path = PathBuf::from(&self.transcript_path);
                if path.metadata().map_err(|e| e.to_string())?.len() > 50_000_000 {
                    return Err("Transcript exceeds the 50 MB review limit".into());
                }
                let data: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())?;
                if !data.get("segments").is_some_and(|s| s.is_array()) {
                    return Err("Transcript JSON must contain a segments array".into());
                }
                if !data["segments"].as_array().unwrap().iter().all(|segment| {
                    segment.is_object() && segment.get("text").is_some_and(|text| text.is_string())
                }) {
                    return Err("Each transcript segment must be an object containing text".into());
                }
                Ok(data)
            };
            match load() {
                Ok(data) => {
                    self.transcript = Some(data);
                    self.status = "Transcript loaded. Speaker labels are editable.".into();
                }
                Err(error) => self.status = error,
            }
        }
        if let Some(data) = self.transcript.as_mut() {
            if ui.button("Save edited copy…").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .set_file_name("transcript_edited.json")
                    .save_file()
            {
                let saved = (|| -> Result<(), Box<dyn std::error::Error>> {
                    let mut file = std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(path)?;
                    file.write_all(&serde_json::to_vec_pretty(data)?)?;
                    file.sync_all()?;
                    Ok(())
                })();
                self.status = match saved {
                    Ok(()) => "Edited copy saved".into(),
                    Err(error) => format!("Could not save (choose a new filename): {error}"),
                };
            }
            ui.label("Edit a speaker label for each segment. Source text and translations are preserved.");
            egui::ScrollArea::vertical()
                .max_height(400.0)
                .show(ui, |ui| {
                    for (index, segment) in data["segments"]
                        .as_array_mut()
                        .unwrap()
                        .iter_mut()
                        .enumerate()
                    {
                        ui.push_id(index, |ui| {
                            ui.group(|ui| {
                                let mut label =
                                    segment["speaker_label"].as_str().unwrap_or("").to_owned();
                                ui.horizontal(|ui| {
                                    ui.label("Speaker");
                                    if ui.text_edit_singleline(&mut label).changed() {
                                        segment["speaker_label"] = label.into();
                                    }
                                });
                                ui.label(segment["text"].as_str().unwrap_or(""));
                                if let Some(translations) = segment["translations"].as_object() {
                                    for (language, text) in translations {
                                        ui.label(format!(
                                            "{language}: {}",
                                            text.as_str().unwrap_or("")
                                        ));
                                    }
                                }
                            });
                            ui.add_space(10.0);
                        });
                    }
                });
        }
    }
}

impl eframe::App for SpeechScribe {
    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        let mut finished = None;
        if let Some(events) = &self.events {
            while let Ok(event) = events.try_recv() {
                match event {
                    Event::Log(line) => {
                        self.log.push_str(&line);
                        self.log.push('\n');
                        if self.log.len() > 100_000 {
                            let boundary = self
                                .log
                                .char_indices()
                                .find(|(i, _)| *i >= 20_000)
                                .map(|(i, _)| i)
                                .unwrap_or(0);
                            self.log.drain(..boundary);
                        }
                    }
                    Event::Done(success) => finished = Some(success),
                }
            }
        }
        if let Some(success) = finished {
            self.events = None;
            self.cancel = None;
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
            self.status = if success {
                "Completed"
            } else {
                "Stopped or failed; see details below"
            }
            .into();
        }
        let busy = self.events.is_some();
        egui::Panel::left("navigation")
            .exact_size(205.0)
            .show(ui, |ui| {
                ui.add_space(22.0);
                ui.heading("SpeechScribe");
                ui.label("Speech, on your terms.");
                ui.add_space(32.0);
                for (index, title) in [
                    "Transcribe",
                    "Voice",
                    "Fine-tune",
                    "Review transcript",
                    "Live captions",
                ]
                .iter()
                .enumerate()
                {
                    if ui.selectable_label(self.tab == index, *title).clicked() && !busy {
                        self.tab = index;
                        self.input.clear();
                        self.output.clear();
                    }
                    ui.add_space(12.0);
                }
                ui.separator();
                ui.label("Toolkit executable");
                ui.text_edit_singleline(&mut self.engine);
                ui.add_space(18.0);
                ui.label("Runs as your ordinary user.");
            });
        egui::CentralPanel::default().show(ui, |ui| {
            ui.add_space(20.0); ui.heading(["Turn recordings into words", "Create and transform speech", "Train real model weights", "Review your conversation", "Caption a live meeting"][self.tab]); ui.add_space(20.0);
            ui.add_enabled_ui(!busy, |ui| {
                match self.tab {
                    0 => {
                        path_field(ui,"Audio or video recording", &mut self.input,false,false); ui.add_space(12.0); path_field(ui,"Output folder", &mut self.output,true,false);
                        ui.add_space(12.0); ui.horizontal(|ui| { ui.label("Whisper model"); egui::ComboBox::from_id_salt("model").selected_text(&self.model).show_ui(ui, |ui| { for model in ["tiny","base","small","medium","large-v3"] { ui.selectable_value(&mut self.model,model.into(),model); } }); ui.label("Compute"); egui::ComboBox::from_id_salt("device").selected_text(&self.device).show_ui(ui, |ui| { for device in ["cpu", "cuda", "vulkan"] { ui.selectable_value(&mut self.device, device.into(), device); } }); });
                        if self.device == "vulkan" {
                            path_field(ui, "GGML Whisper model", &mut self.whisper_cpp_model, false, false);
                            ui.label("Vulkan-enabled whisper-cli executable (path or command name)");
                            ui.text_edit_singleline(&mut self.whisper_cpp_binary);
                            ui.label("The GGML file selects the model. Vulkan accelerates Whisper transcription; translation uses CPU.");
                        }
                        ui.checkbox(&mut self.diarize,"Speaker labels with VibeVoice ASR"); if self.diarize { ui.label("Source language (e.g. en)"); ui.text_edit_singleline(&mut self.language); }
                        ui.label("Translate into (optional language code, e.g. fr)"); ui.text_edit_singleline(&mut self.target); ui.checkbox(&mut self.summary,"Create an extractive summary");
                    }
                    1 => {
                        ui.horizontal(|ui| { for (index, title) in ["Speak","Clone reference","Convert speaker"].iter().enumerate() { ui.selectable_value(&mut self.voice_task,index,*title); } });
                        if self.voice_task != 2 { ui.label("Text to speak"); ui.add(egui::TextEdit::multiline(&mut self.text).desired_rows(4).desired_width(f32::INFINITY)); }
                        if self.voice_task == 2 { path_field(ui,"Source recording",&mut self.input,false,false); }
                        if self.voice_task != 0 { path_field(ui,"Reference voice recording",&mut self.reference,false,false); }
                        path_field(ui,"Output WAV",&mut self.output,false,true); ui.label("Use reference recordings you have permission to use.");
                    }
                    2 => {
                        ui.label("Requires transcribed metadata.csv plus WAV recordings and a compatible pretrained Tacotron2 checkpoint.");
                        path_field(ui,"Dataset folder",&mut self.input,true,false); path_field(ui,"Pretrained config JSON",&mut self.config,false,false); path_field(ui,"Pretrained checkpoint",&mut self.checkpoint,false,false); path_field(ui,"Empty output folder",&mut self.output,true,false);
                        ui.horizontal(|ui| { ui.label("Epochs"); ui.add(egui::DragValue::new(&mut self.epochs).range(1..=1000)); }); ui.label("Training may take a long time. Reference profiles do not train model weights.");
                    }
                    3 => self.review(ui),
                    _ => {
                        ui.label("Open your Teams or Zoom meeting and choose an audio device that includes participant audio. This does not join a meeting as a bot.");
                        ui.label("Platform executable"); ui.text_edit_singleline(&mut self.platform_engine);
                        ui.horizontal(|ui| { ui.selectable_value(&mut self.meeting,"teams".into(),"Teams"); ui.selectable_value(&mut self.meeting,"zoom".into(),"Zoom"); });
                        ui.label("FFmpeg input format (pulse, alsa, dshow or avfoundation)"); ui.text_edit_singleline(&mut self.capture_format);
                        ui.label("Audio device (select a loopback/mixed source for participant audio)"); ui.text_edit_singleline(&mut self.audio_device);
                        path_field(ui,"Transcript output folder",&mut self.output,true,false);
                        ui.horizontal(|ui| { ui.label("Duration in seconds"); ui.add(egui::DragValue::new(&mut self.duration).range(1..=86400)); });
                        if let Some(server) = &mut self.caption_server && server.try_wait().ok().flatten().is_some() { self.caption_server = None; }
                        if self.caption_server.is_none() && ui.button("Start caption viewer").clicked() {
                            match Command::new(&self.platform_engine).args(["caption-server"]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() { Ok(server) => { self.caption_server=Some(server); self.status="Open http://127.0.0.1:8765 in your browser".into(); }, Err(error) => self.status=error.to_string() }
                        }
                        ui.label("Caption viewer: http://127.0.0.1:8765");
                    }
                }
                ui.add_space(20.0); if self.tab != 3 && ui.button(egui::RichText::new("Start processing").size(17.0)).clicked() { self.start(); }
            });
            ui.horizontal(|ui| { ui.label(&self.status); if busy && ui.button("Stop").clicked() && let Some(cancel) = &self.cancel { let _ = cancel.send(()); self.status = "Stopping…".into(); } });
            if !self.log.is_empty() { ui.add_space(16.0); ui.separator(); ui.label("Activity"); egui::ScrollArea::vertical().max_height(250.0).stick_to_bottom(true).show(ui, |ui| { ui.add(egui::TextEdit::multiline(&mut self.log).font(egui::TextStyle::Monospace).desired_width(f32::INFINITY).interactive(false)); }); }
        });
        if busy {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
    }
}

impl Drop for SpeechScribe {
    fn drop(&mut self) {
        if let Some(cancel) = &self.cancel {
            let _ = cancel.send(());
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        if let Some(server) = &mut self.caption_server {
            let _ = server.kill();
            let _ = server.wait();
        }
    }
}

fn main() -> eframe::Result {
    eframe::run_native(
        "SpeechScribe",
        eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_inner_size([1060.0, 800.0])
                .with_min_inner_size([800.0, 650.0]),
            ..Default::default()
        },
        Box::new(|cc| {
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            cc.egui_ctx.style_mut_of(egui::Theme::Dark, |style| {
                style.spacing.item_spacing = egui::vec2(12.0, 12.0);
                style.visuals.selection.bg_fill = egui::Color32::from_rgb(42, 99, 190);
                style.visuals.panel_fill = egui::Color32::from_rgb(15, 22, 34);
                style
                    .text_styles
                    .insert(egui::TextStyle::Body, egui::FontId::proportional(16.0));
                style
                    .text_styles
                    .insert(egui::TextStyle::Button, egui::FontId::proportional(16.0));
            });
            Ok(Box::new(SpeechScribe::default()))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn filenames_are_separate_arguments() {
        let mut app = SpeechScribe::default();
        app.input = "/tmp/a; echo secret.wav".into();
        app.output = "/tmp/out folder".into();
        app.summary = true;
        let args = app.arguments().unwrap();
        assert_eq!(args[1], app.input);
        assert!(args.contains(&"--summarize".to_string()));
    }
    #[test]
    fn missing_inputs_do_not_launch_work() {
        assert!(SpeechScribe::default().arguments().is_err());
    }

    #[test]
    fn vulkan_requires_a_model_and_preserves_paths() {
        let mut app = SpeechScribe::default();
        app.input = "/tmp/input.wav".into();
        app.output = "/tmp/output".into();
        app.device = "vulkan".into();
        assert!(app.arguments().is_err());
        app.whisper_cpp_model = "/tmp/model with spaces.bin".into();
        app.whisper_cpp_binary = "/tmp/whisper-cli".into();
        let args = app.arguments().unwrap();
        assert!(args.windows(2).any(|pair| pair == ["--device", "vulkan"]));
        assert!(
            args.windows(2)
                .any(|pair| pair == ["--whisper-cpp-model", "/tmp/model with spaces.bin"])
        );
        app.diarize = true;
        assert!(app.arguments().is_err());
    }
}
