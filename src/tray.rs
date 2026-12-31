#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    #[cfg(any(windows, target_os = "macos", feature = "linux-tray"))]
    ShowWindow,
    #[cfg(any(windows, target_os = "macos", feature = "linux-tray"))]
    StopAll,
    #[cfg(any(windows, target_os = "macos", feature = "linux-tray"))]
    Quit,
}

#[cfg(any(windows, target_os = "macos", feature = "linux-tray"))]
mod inner {
    use super::TrayAction;
    use tray_icon::menu::{Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
    use tray_icon::{Icon, TrayIcon, TrayIconBuilder};

    pub struct SystemTrayController {
        _tray: TrayIcon,
        id_show: MenuId,
        id_stop_all: MenuId,
        id_quit: MenuId,
    }

    impl SystemTrayController {
        pub fn new() -> Result<Self, String> {
            const ICON_RGBA: &[u8] = include_bytes!("../assets/icon_64.rgba");
            let icon = Icon::from_rgba(ICON_RGBA.to_vec(), 64, 64)
                .map_err(|e| format!("Tray icon load failed: {e}"))?;

            let menu = Menu::new();
            let item_show = MenuItem::new("Show llama-launcher", true, None);
            let item_stop = MenuItem::new("Stop All Servers", true, None);
            let item_quit = MenuItem::new("Quit", true, None);

            let id_show = item_show.id().clone();
            let id_stop_all = item_stop.id().clone();
            let id_quit = item_quit.id().clone();

            let _ = menu.append(&item_show);
            let _ = menu.append(&item_stop);
            let _ = menu.append(&PredefinedMenuItem::separator());
            let _ = menu.append(&item_quit);

            let tray = TrayIconBuilder::new()
                .with_menu(Box::new(menu))
                .with_tooltip("llama-launcher")
                .with_icon(icon)
                .build()
                .map_err(|e| format!("Tray build failed: {e}"))?;

            Ok(Self {
                _tray: tray,
                id_show,
                id_stop_all,
                id_quit,
            })
        }

        pub fn poll_action(&self) -> Option<TrayAction> {
            if let Ok(ev) = MenuEvent::receiver().try_recv() {
                if ev.id == self.id_show {
                    return Some(TrayAction::ShowWindow);
                }
                if ev.id == self.id_stop_all {
                    return Some(TrayAction::StopAll);
                }
                if ev.id == self.id_quit {
                    return Some(TrayAction::Quit);
                }
            }
            None
        }
    }

    pub fn is_supported() -> bool {
        true
    }
}

#[cfg(not(any(windows, target_os = "macos", feature = "linux-tray")))]
mod inner {
    use super::TrayAction;

    pub struct SystemTrayController;

    impl SystemTrayController {
        pub fn new() -> Result<Self, String> {
            Err("System tray on Linux requires compiling with --features linux-tray".to_string())
        }

        pub fn poll_action(&self) -> Option<TrayAction> {
            None
        }
    }

    pub fn is_supported() -> bool {
        false
    }
}

pub use inner::{is_supported, SystemTrayController};
