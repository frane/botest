//! The translucent window a Mac app is expected to have, since the framework has none.
//!
//! NSH draws with the platform's widgets but exposes no window material on any desktop
//! platform: the only material API in the crate is `BackdropMaterial`, documented as iOS
//! only. So the sidebar cannot blur the desktop behind it through NSH, and a window that
//! does not is the single thing that most makes a Mac app look like a web page in a
//! frame.
//!
//! This reaches past the framework to AppKit and does it directly: an `NSVisualEffectView`
//! installed behind the window's content, with the window itself made non-opaque and its
//! background cleared so the material shows through. `BehindWindow` is the blending mode
//! a sidebar uses - it samples the desktop, not the app - and `Sidebar` is the material
//! Finder and Mail use for exactly this surface.
//!
//! It is applied after the first frame, because the window does not exist until NSH has
//! made one, and it is a no-op if anything is missing rather than a panic: a window that
//! is merely opaque is worth far less than a window that crashes.

/// Schedules [`apply`] on the main thread.
///
/// NSH's engine thread is not AppKit's main thread, so calling `apply` from a component
/// finds no `MainThreadMarker` and does nothing. Every AppKit call here has to be handed
/// to the main queue.
#[cfg(target_os = "macos")]
pub fn apply_on_main() {
    dispatch2::DispatchQueue::main().exec_async(|| {
        apply();
    });
}

#[cfg(not(target_os = "macos"))]
pub fn apply_on_main() {}

#[cfg(target_os = "macos")]
pub fn apply() -> bool {
    use objc2::rc::Retained;
    use objc2_app_kit::{
        NSApplication, NSAutoresizingMaskOptions, NSColor, NSVisualEffectBlendingMode, NSVisualEffectMaterial,
        NSVisualEffectState, NSVisualEffectView, NSWindow,
    };
    use objc2_foundation::MainThreadMarker;

    let Some(mtm) = MainThreadMarker::new() else {
        // AppKit is main-thread only. Called from anywhere else, do nothing.
        eprintln!("vibrancy: not the main thread");
        return false;
    };
    let app = NSApplication::sharedApplication(mtm);
    let windows = app.windows();
    let Some(window): Option<Retained<NSWindow>> = windows.iter().next() else {
        eprintln!("vibrancy: no window yet");
        return false;
    };

    // The material can only show through a window that is not painting over it.
    window.setOpaque(false);
    window.setBackgroundColor(Some(&NSColor::clearColor()));

    let Some(content) = window.contentView() else {
        return false;
    };
    let effect = NSVisualEffectView::new(mtm);
    effect.setFrame(content.bounds());
    effect.setMaterial(NSVisualEffectMaterial::Sidebar);
    // Sample the desktop behind the window, not the app's own pixels. `WithinWindow`
    // would blur whatever NSH had already drawn, which is not the effect.
    effect.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
    // Keep the material live when the window is not frontmost; `FollowsWindowActiveState`
    // makes a background window flatten, which reads as the app having lost its styling.
    effect.setState(NSVisualEffectState::Active);
    effect.setAutoresizingMask(
        NSAutoresizingMaskOptions::ViewWidthSizable | NSAutoresizingMaskOptions::ViewHeightSizable,
    );
    // Behind everything NSH draws, at the bottom of the content view's subviews.
    content.addSubview_positioned_relativeTo(&effect, objc2_app_kit::NSWindowOrderingMode::Below, None);
    eprintln!("vibrancy: NSVisualEffectView installed");
    true
}

// There is no `apply` off macOS on purpose. `apply_on_main` is already a no-op there and
// is the only caller, so a stub would be dead code - which on Windows and Linux is not a
// harmless extra: it is a warning in a build this project wants to keep clean, and the
// first warning is what every later one hides behind.
