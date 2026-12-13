// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ImmersiveMap engine for Android: the binding the Kotlin library
//! calls. The engine itself is the core's native renderer, `map-render`
//! (ImmersiveMapCore), tested there on the host and on a device.
//!
//! UniFFI generates the Kotlin side from this crate's exports
//! (`ImmersiveMapEngine`, in `android`). One call it cannot make is
//! hand-written JNI: the native window of an `android.view.Surface`.

uniffi::setup_scaffolding!();

mod android;
