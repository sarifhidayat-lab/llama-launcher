use crate::server::local_connect_host;
use crate::ui::{theme, LlamaLauncherApp};
use eframe::egui;

impl LlamaLauncherApp {
    pub fn draw_connect_client_drawer(&mut self, ctx: &egui::Context) {
        let Some(model_idx) = self.selected_model_index() else {
            self.connect_drawer_open = false;
            return;
        };
        let model = self.config.models[model_idx].clone();
        let Some(profile) = model.active_profile().cloned() else {
            self.connect_drawer_open = false;
            return;
        };

        let mut open = self.connect_drawer_open;
        let mut copied_msg: Option<String> = None;

        let subtitle = format!("{}  |  {}", model.name, profile.name);
        theme::draw_side_drawer(
            ctx,
            "connect_client_drawer",
            theme::DrawerSide::Right,
            "Connect Coding Agent / Client",
            &mut open,
            |ui| {
                ui.weak(&subtitle);
            },
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.connect_use_router, "Use Auto-Model Router")
                        .on_hover_text("Target the unified Auto-Model Router port instead of a single server port");
                    if let Some(ref lan) = self.cached_lan_ip {
                        ui.checkbox(&mut self.connect_use_lan, format!("Use LAN IP ({lan})"));
                    }
                });
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    for target in crate::clients::ClientTarget::ALL {
                        ui.selectable_value(&mut self.connect_target, target, target.label());
                    }
                });
                ui.separator();

                let resolved_backend = self.resolve_profile_runtime(&model, &profile).backend;
                let mag_model_id = self
                    .instances
                    .get(&crate::magnitude::MAGNITUDE_PORT)
                    .and_then(|i| i.snapshot.record.magnitude_model_id.as_deref());

                let override_host = if self.connect_use_lan {
                    self.cached_lan_ip.as_deref()
                } else if self.connect_use_router {
                    Some(local_connect_host(&self.config.router.host))
                } else {
                    None
                };
                let override_port = self.connect_use_router.then_some(self.config.router.port);
                let override_key = if self.connect_use_router {
                    Some(self.config.router.api_key.as_str())
                } else {
                    None
                };

                let snippet = crate::clients::generate_client_snippet_for_backend(
                    self.connect_target,
                    &model,
                    &profile,
                    resolved_backend,
                    self.connect_use_router,
                    override_host,
                    override_port,
                    override_key,
                    mag_model_id,
                );
                if resolved_backend == crate::model::RuntimeBackend::Magnitude {
                    ui.colored_label(
                        theme::ACCENT_CYAN,
                        egui::RichText::new(if self.connect_use_router {
                            "Tip: Uncheck 'Use Auto-Model Router' to connect directly to :10100/inference/v1 with zero proxy hop."
                        } else {
                            "Direct Fast Path active: zero proxy hop straight to Magnitude :10100."
                        })
                        .small(),
                    );
                    ui.add_space(4.0);
                }
                ui.strong(&snippet.title);
                ui.weak(&snippet.hint);
                ui.add_space(6.0);

                let mut code_buf = snippet.code.clone();
                ui.add(
                    egui::TextEdit::multiline(&mut code_buf)
                        .font(egui::TextStyle::Monospace)
                        .desired_width(f32::INFINITY)
                        .desired_rows(10)
                        .interactive(true),
                );
                ui.add_space(8.0);
                if ui
                    .button(
                        egui::RichText::new("Copy Configuration")
                            .color(theme::ACCENT_CYAN)
                            .strong(),
                    )
                    .clicked()
                {
                    ctx.copy_text(snippet.code);
                    copied_msg = Some(format!("Copied {} config", self.connect_target.label()));
                }
            },
            |_ui| {},
        );

        self.connect_drawer_open = open;
        if let Some(msg) = copied_msg {
            self.set_toast(msg);
        }
    }
}
