use crate::all_sky::interface::AllSkyImager;
use crate::constants::Float;
use crate::input::Input;
use crate::types::{Baselines, Visibilities};
use rwh_06::{HasDisplayHandle, HasWindowHandle};
use softbuffer::{Context, Surface};
use std::num::NonZeroU32;
use std::ops::Deref;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop, OwnedDisplayHandle};
use winit::window::{Window, WindowAttributes, WindowId};

/// Redraw the screen at a different size
pub fn resize(
    surface: &mut Surface<impl HasDisplayHandle, impl HasWindowHandle>,
    surface_size: dpi::PhysicalSize<u32>,
) {
    // Handle zero-sized buffers.
    //
    // FIXME(madsmtm): This should be done by softbuffer internally in the future:
    // https://github.com/rust-windowing/softbuffer/issues/238
    let (Some(width), Some(height)) = (
        NonZeroU32::new(surface_size.width),
        NonZeroU32::new(surface_size.height),
    ) else {
        return;
    };

    surface
        .resize(width, height)
        .expect("Failed to resize the softbuffer surface");
}

struct App {
    surface: Option<Surface<OwnedDisplayHandle, Box<dyn Window>>>,
    pixels: Vec<Float>,
    input: Input,
    // f: Box<dyn Fn(&Self, &mut [Float], u16, f64, Baselines, Visibilities)>,
    f: Box<dyn AllSkyImager>,
}

fn from_u8_rgb(r: u8, g: u8, b: u8) -> u32 {
    let (r, g, b) = (r as u32, g as u32, b as u32);
    (255 << 24) | (r << 16) | (g << 8) | b
}

impl ApplicationHandler for App {
    fn can_create_surfaces(&mut self, event_loop: &dyn ActiveEventLoop) {
        let window_attributes = WindowAttributes::default();
        let window = event_loop
            .create_window(window_attributes)
            .expect("failed creating window");

        let context =
            Context::new(event_loop.owned_display_handle()).expect("failed creating context");
        let surface = Surface::new(&context, window).expect("failed creating surface");
        self.surface = Some(surface);
    }

    fn window_event(&mut self, event_loop: &dyn ActiveEventLoop, _: WindowId, event: WindowEvent) {
        // info!("{event:?}");
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::SurfaceResized(surface_size) => {
                let surface = self
                    .surface
                    .as_mut()
                    .expect("resize event without a surface");
                surface_size.height;
                resize(surface, surface_size);
                surface.window().request_redraw();
            }
            WindowEvent::RedrawRequested => {
                let surface = self
                    .surface
                    .as_mut()
                    .expect("redraw event without a surface");

                // Notify that you're about to draw.
                surface.window().pre_present_notify();

                // Draw.
                let mut buffer = surface
                    .buffer_mut()
                    .expect("Failed to get the softbuffer buffer");
                // tracing::info!(self.zoom.zoom);

                // TODO(Corne): Surface buffer to pixel mapping and scaling
                self.f.all_sky(
                    &mut *self.pixels,
                    self.input.image_size,
                    1e6,
                    &self.input.baselines,
                    &self.input.visibilities,
                );
                for (i, elem) in buffer.iter_mut().enumerate() {
                    if (i < self.input.image_size ^ 2) {
                        *elem = self.pixels[i] as u32;
                    }
                }

                buffer
                    .present()
                    .expect("Failed to present the softbuffer buffer");

                // For contiguous redraw loop you can request a redraw from here.
                surface.window().request_redraw();
            }
            _ => (),
        }
    }
}

pub fn render(input: Input, f: impl AllSkyImager + 'static) {
    let event_loop = EventLoop::new().expect("Failed to retrieve new event loop");
    let pixels = vec![0.0 as Float; input.image_size * input.image_size];
    // For alternative loop run options see `pump_events` and `run_on_demand` examples.
    let app = App {
        surface: None,
        input,
        pixels,
        f: Box::new(f),
    };

    event_loop
        .run_app(app)
        .expect("Failed to run app on event loop");
}
