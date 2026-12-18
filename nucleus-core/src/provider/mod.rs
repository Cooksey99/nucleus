//! LLM provider abstraction layer.
//!
//! This module defines a common interface for different LLM backends
//! (Ollama, mistral.rs, etc.) to provide chat completions and embeddings.

mod factory;
pub mod grok;
pub mod mistralrs;
pub mod ollama;
mod types;

#[cfg(any(target_os = "macos", feature = "coreml"))]
pub mod coreml;

// Re-export common types
pub use types::{
    ChatRequest, ChatResponse, EmbedRequest, EmbedResponse, Message, Provider, ProviderError,
    ProviderType, Result, StructuredOutput, Tool, ToolCall, ToolCallFunction, ToolFunction, Usage,
};

// Re-export provider implementations
pub use factory::create_provider;
pub use grok::{
    is_logged_in as grok_logged_in, login as grok_login, logout as grok_logout,
    session_status as grok_session_status, GrokProvider, SessionStatus as GrokSessionStatus,
};
pub use mistralrs::MistralRsProvider;
pub use ollama::OllamaProvider;

#[cfg(any(target_os = "macos", feature = "coreml"))]
pub use coreml::CoreMLProvider;
