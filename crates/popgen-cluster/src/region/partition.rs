//! Region partitioning for spatial distribution

use crate::message::{RegionAssignment, RegionId, WorkerId};
use popgen_core::AgentId;
use std::collections::HashMap;

/// A spatial region in the world
#[derive(Debug, Clone)]
pub struct Region {
    /// Region ID
    pub id: RegionId,
    /// Bounding box: ((min_x, min_y), (max_x, max_y))
    pub bounds: ((f32, f32), (f32, f32)),
    /// Agent IDs in this region
    pub agents: Vec<AgentId>,
    /// Assigned worker
    pub worker: Option<WorkerId>,
}

impl Region {
    /// Create a new region
    pub fn new(id: RegionId, bounds: ((f32, f32), (f32, f32))) -> Self {
        Self {
            id,
            bounds,
            agents: Vec::new(),
            worker: None,
        }
    }

    /// Check if a position is within this region
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.bounds.0 .0
            && x < self.bounds.1 .0
            && y >= self.bounds.0 .1
            && y < self.bounds.1 .1
    }

    /// Get the center of this region
    pub fn center(&self) -> (f32, f32) {
        (
            (self.bounds.0 .0 + self.bounds.1 .0) / 2.0,
            (self.bounds.0 .1 + self.bounds.1 .1) / 2.0,
        )
    }

    /// Convert to assignment info
    pub fn to_assignment(&self) -> RegionAssignment {
        RegionAssignment {
            region_id: self.id,
            bounds: self.bounds,
            agent_ids: self.agents.clone(),
        }
    }
}

/// Manager for region partitioning
pub struct RegionManager {
    region_size: f32,
    regions: HashMap<RegionId, Region>,
    worker_regions: HashMap<WorkerId, Vec<RegionId>>,
    next_region_id: u32,
}

impl RegionManager {
    /// Create a new region manager
    pub fn new(region_size: f32) -> Self {
        Self {
            region_size,
            regions: HashMap::new(),
            worker_regions: HashMap::new(),
            next_region_id: 0,
        }
    }

    /// Initialize regions for world bounds
    pub fn initialize(&mut self, world_bounds: ((f32, f32), (f32, f32))) {
        let ((min_x, min_y), (max_x, max_y)) = world_bounds;

        let cols = ((max_x - min_x) / self.region_size).ceil() as u32;
        let rows = ((max_y - min_y) / self.region_size).ceil() as u32;

        self.regions.clear();
        self.worker_regions.clear();
        self.next_region_id = 0;

        for row in 0..rows {
            for col in 0..cols {
                let region_id = RegionId(self.next_region_id);
                self.next_region_id += 1;

                let bounds = (
                    (
                        min_x + col as f32 * self.region_size,
                        min_y + row as f32 * self.region_size,
                    ),
                    (
                        (min_x + (col + 1) as f32 * self.region_size).min(max_x),
                        (min_y + (row + 1) as f32 * self.region_size).min(max_y),
                    ),
                );

                self.regions
                    .insert(region_id, Region::new(region_id, bounds));
            }
        }

        tracing::info!(
            regions = self.regions.len(),
            rows = rows,
            cols = cols,
            "Initialized region grid"
        );
    }

    /// Get region for a position
    pub fn get_region_at(&self, x: f32, y: f32) -> Option<RegionId> {
        for region in self.regions.values() {
            if region.contains(x, y) {
                return Some(region.id);
            }
        }
        None
    }

    /// Assign regions to a worker
    pub fn assign_regions(&mut self, worker: WorkerId, count: usize) -> Vec<RegionAssignment> {
        let mut assignments = Vec::new();

        // Find unassigned regions
        let unassigned: Vec<RegionId> = self
            .regions
            .values()
            .filter(|r| r.worker.is_none())
            .map(|r| r.id)
            .take(count)
            .collect();

        for region_id in unassigned {
            if let Some(region) = self.regions.get_mut(&region_id) {
                region.worker = Some(worker);
                assignments.push(region.to_assignment());
            }
        }

        // Track worker's regions
        self.worker_regions
            .entry(worker)
            .or_default()
            .extend(assignments.iter().map(|a| a.region_id));

        assignments
    }

    /// Get worker for a region
    pub fn get_worker(&self, region: RegionId) -> Option<WorkerId> {
        self.regions.get(&region).and_then(|r| r.worker)
    }

    /// Unassign all regions from a worker
    pub fn unassign_worker(&mut self, worker: WorkerId) {
        if let Some(region_ids) = self.worker_regions.remove(&worker) {
            for region_id in region_ids {
                if let Some(region) = self.regions.get_mut(&region_id) {
                    region.worker = None;
                }
            }
        }
    }

    /// Add agent to region
    pub fn add_agent(&mut self, region_id: RegionId, agent_id: AgentId) {
        if let Some(region) = self.regions.get_mut(&region_id) {
            if !region.agents.contains(&agent_id) {
                region.agents.push(agent_id);
            }
        }
    }

    /// Remove agent from region
    pub fn remove_agent(&mut self, region_id: RegionId, agent_id: AgentId) {
        if let Some(region) = self.regions.get_mut(&region_id) {
            region.agents.retain(|id| *id != agent_id);
        }
    }

    /// Get all regions
    pub fn regions(&self) -> impl Iterator<Item = &Region> {
        self.regions.values()
    }

    /// Get region by ID
    pub fn get_region(&self, id: RegionId) -> Option<&Region> {
        self.regions.get(&id)
    }

    /// Get number of regions
    pub fn region_count(&self) -> usize {
        self.regions.len()
    }

    /// Get number of assigned regions
    pub fn assigned_count(&self) -> usize {
        self.regions.values().filter(|r| r.worker.is_some()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_region_contains() {
        let region = Region::new(RegionId(0), ((0.0, 0.0), (100.0, 100.0)));

        assert!(region.contains(50.0, 50.0));
        assert!(region.contains(0.0, 0.0));
        assert!(!region.contains(100.0, 100.0)); // Exclusive upper bound
        assert!(!region.contains(-1.0, 50.0));
    }

    #[test]
    fn test_region_manager() {
        let mut manager = RegionManager::new(100.0);
        manager.initialize(((0.0, 0.0), (500.0, 500.0)));

        // Should have 5x5 = 25 regions
        assert_eq!(manager.region_count(), 25);

        // Test position lookup
        let region = manager.get_region_at(50.0, 50.0);
        assert!(region.is_some());

        // Test assignment
        let worker = WorkerId(1);
        let assignments = manager.assign_regions(worker, 5);
        assert_eq!(assignments.len(), 5);
        assert_eq!(manager.assigned_count(), 5);
    }
}
