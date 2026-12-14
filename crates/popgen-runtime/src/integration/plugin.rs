//! Plugin registry for condition system plugins

use parking_lot::RwLock;
use popgen_core::agent::CoreState;
use popgen_core::plugin::{ConditionCheckResult, ConditionSystem, PluginMeta, TickContext};
use popgen_core::{AnyEvent, ConditionId};
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{debug, info};

/// Plugin wrapper with metadata
struct PluginEntry {
    /// Plugin metadata
    meta: PluginMeta,
    /// Plugin instance
    plugin: Box<dyn ConditionSystem>,
    /// Whether plugin is enabled
    enabled: bool,
}

/// Registry for condition system plugins
pub struct PluginRegistry {
    /// Registered plugins by ID
    plugins: RwLock<HashMap<ConditionId, PluginEntry>>,

    /// Plugin execution order
    execution_order: RwLock<Vec<ConditionId>>,
}

impl PluginRegistry {
    /// Create a new plugin registry
    pub fn new() -> Self {
        Self {
            plugins: RwLock::new(HashMap::new()),
            execution_order: RwLock::new(Vec::new()),
        }
    }

    /// Register a plugin
    pub fn register(&self, plugin: Box<dyn ConditionSystem>) -> ConditionId {
        let meta = plugin.metadata();
        let id = meta.id;

        info!(
            plugin_id = %id.0,
            name = %meta.name,
            version = %meta.version,
            "Registering plugin"
        );

        let entry = PluginEntry {
            meta,
            plugin,
            enabled: true,
        };

        self.plugins.write().insert(id, entry);
        self.execution_order.write().push(id);

        id
    }

    /// Unregister a plugin
    pub fn unregister(&self, id: ConditionId) -> bool {
        let removed = self.plugins.write().remove(&id).is_some();
        if removed {
            self.execution_order.write().retain(|&x| x != id);
            info!(plugin_id = %id.0, "Unregistered plugin");
        }
        removed
    }

    /// Enable a plugin
    pub fn enable(&self, id: ConditionId) -> bool {
        if let Some(entry) = self.plugins.write().get_mut(&id) {
            entry.enabled = true;
            debug!(plugin_id = %id.0, "Enabled plugin");
            true
        } else {
            false
        }
    }

    /// Disable a plugin
    pub fn disable(&self, id: ConditionId) -> bool {
        if let Some(entry) = self.plugins.write().get_mut(&id) {
            entry.enabled = false;
            debug!(plugin_id = %id.0, "Disabled plugin");
            true
        } else {
            false
        }
    }

    /// Check if plugin is enabled
    pub fn is_enabled(&self, id: ConditionId) -> bool {
        self.plugins
            .read()
            .get(&id)
            .map(|e| e.enabled)
            .unwrap_or(false)
    }

    /// Get plugin metadata
    pub fn get_metadata(&self, id: ConditionId) -> Option<PluginMeta> {
        self.plugins.read().get(&id).map(|e| e.meta.clone())
    }

    /// Get all plugin metadata
    pub fn all_metadata(&self) -> Vec<PluginMeta> {
        self.plugins
            .read()
            .values()
            .map(|e| e.meta.clone())
            .collect()
    }

    /// Get enabled plugin IDs in execution order
    pub fn enabled_plugins(&self) -> Vec<ConditionId> {
        let plugins = self.plugins.read();
        self.execution_order
            .read()
            .iter()
            .filter(|id| plugins.get(id).map(|e| e.enabled).unwrap_or(false))
            .copied()
            .collect()
    }

    /// Apply all enabled condition systems to one agent for this tick.
    ///
    /// Each system is gated by its own `check()` (which encodes daily cadence,
    /// eligibility, etc.); `apply()` runs only when the check is active. Returns
    /// the accumulated events the systems emitted (deaths, births, …) for the
    /// caller to route.
    pub fn apply_all(&self, state: &mut CoreState, ctx: &TickContext) -> Vec<AnyEvent> {
        let plugins = self.plugins.read();
        let order = self.execution_order.read();
        let mut events = Vec::new();

        for id in order.iter() {
            if let Some(entry) = plugins.get(id) {
                if entry.enabled
                    && !matches!(
                        entry.plugin.check(state, ctx),
                        ConditionCheckResult::Inactive
                    )
                {
                    events.extend(entry.plugin.apply(state, ctx));
                }
            }
        }

        events
    }

    /// Get number of registered plugins
    pub fn count(&self) -> usize {
        self.plugins.read().len()
    }

    /// Get number of enabled plugins
    pub fn enabled_count(&self) -> usize {
        self.plugins.read().values().filter(|e| e.enabled).count()
    }

    /// Clear all plugins
    pub fn clear(&self) {
        self.plugins.write().clear();
        self.execution_order.write().clear();
    }

    /// Set execution order
    pub fn set_order(&self, order: Vec<ConditionId>) {
        *self.execution_order.write() = order;
    }

    /// With a plugin (for mutation)
    pub fn with_plugin<F, R>(&self, id: ConditionId, f: F) -> Option<R>
    where
        F: FnOnce(&dyn ConditionSystem) -> R,
    {
        let plugins = self.plugins.read();
        plugins.get(&id).map(|e| f(e.plugin.as_ref()))
    }

    /// With a mutable plugin
    pub fn with_plugin_mut<F, R>(&self, id: ConditionId, f: F) -> Option<R>
    where
        F: FnOnce(&mut dyn ConditionSystem) -> R,
    {
        let mut plugins = self.plugins.write();
        plugins.get_mut(&id).map(|e| f(e.plugin.as_mut()))
    }
}

impl Default for PluginRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Shared plugin registry handle
pub type SharedPluginRegistry = Arc<PluginRegistry>;

#[cfg(test)]
mod tests {
    use super::*;
    use popgen_core::plugin::{ConditionCheckResult, PluginMeta};
    use uuid::Uuid;

    /// Test plugin implementation
    struct TestPlugin {
        meta: PluginMeta,
    }

    impl TestPlugin {
        fn new(name: &str) -> Self {
            Self {
                meta: PluginMeta {
                    id: ConditionId(Uuid::new_v4()),
                    name: name.to_string(),
                    version: "1.0.0".to_string(),
                    description: "Test plugin".to_string(),
                    author: "Test".to_string(),
                },
            }
        }
    }

    impl ConditionSystem for TestPlugin {
        fn metadata(&self) -> PluginMeta {
            self.meta.clone()
        }

        fn check(
            &self,
            _state: &popgen_core::agent::CoreState,
            _ctx: &TickContext,
        ) -> ConditionCheckResult {
            ConditionCheckResult::Inactive
        }

        fn apply(
            &self,
            _state: &mut popgen_core::agent::CoreState,
            _ctx: &TickContext,
        ) -> Vec<popgen_core::AnyEvent> {
            vec![]
        }
    }

    #[test]
    fn test_register_plugin() {
        let registry = PluginRegistry::new();

        let plugin = Box::new(TestPlugin::new("Test"));
        let id = registry.register(plugin);

        assert_eq!(registry.count(), 1);
        assert!(registry.is_enabled(id));
    }

    #[test]
    fn test_disable_enable_plugin() {
        let registry = PluginRegistry::new();

        let plugin = Box::new(TestPlugin::new("Test"));
        let id = registry.register(plugin);

        assert!(registry.is_enabled(id));

        registry.disable(id);
        assert!(!registry.is_enabled(id));

        registry.enable(id);
        assert!(registry.is_enabled(id));
    }

    #[test]
    fn test_unregister_plugin() {
        let registry = PluginRegistry::new();

        let plugin = Box::new(TestPlugin::new("Test"));
        let id = registry.register(plugin);

        assert_eq!(registry.count(), 1);

        registry.unregister(id);
        assert_eq!(registry.count(), 0);
    }

    #[test]
    fn test_execution_order() {
        let registry = PluginRegistry::new();

        let id1 = registry.register(Box::new(TestPlugin::new("First")));
        let id2 = registry.register(Box::new(TestPlugin::new("Second")));
        let id3 = registry.register(Box::new(TestPlugin::new("Third")));

        let order = registry.enabled_plugins();
        assert_eq!(order, vec![id1, id2, id3]);

        // Change order
        registry.set_order(vec![id3, id1, id2]);
        let new_order = registry.enabled_plugins();
        assert_eq!(new_order, vec![id3, id1, id2]);
    }
}
