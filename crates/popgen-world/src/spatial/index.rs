//! Grid-based spatial index for fast nearby queries

use dashmap::DashMap;
use popgen_core::NodeId;
use std::collections::HashSet;

/// Grid-based spatial index for nodes
///
/// Divides the world into cells of a fixed size for O(1) nearby queries.
pub struct SpatialIndex {
    /// Size of each grid cell
    cell_size: f32,

    /// Map from grid cell coordinates to nodes in that cell
    grid: DashMap<(i32, i32), HashSet<NodeId>>,

    /// Map from node ID to its position
    node_positions: DashMap<NodeId, (f32, f32)>,
}

impl SpatialIndex {
    /// Create a new spatial index with the given cell size
    pub fn new(cell_size: f32) -> Self {
        Self {
            cell_size,
            grid: DashMap::new(),
            node_positions: DashMap::new(),
        }
    }

    /// Get the grid cell for a position
    fn cell_for(&self, position: (f32, f32)) -> (i32, i32) {
        (
            (position.0 / self.cell_size).floor() as i32,
            (position.1 / self.cell_size).floor() as i32,
        )
    }

    /// Insert a node at a position
    pub fn insert(&self, node: NodeId, position: (f32, f32)) {
        // Remove from old position if exists
        self.remove(node);

        // Add to grid
        let cell = self.cell_for(position);
        self.grid.entry(cell).or_default().insert(node);

        // Track position
        self.node_positions.insert(node, position);
    }

    /// Remove a node from the index
    pub fn remove(&self, node: NodeId) {
        if let Some((_, position)) = self.node_positions.remove(&node) {
            let cell = self.cell_for(position);
            if let Some(mut nodes) = self.grid.get_mut(&cell) {
                nodes.remove(&node);
            }
        }
    }

    /// Update a node's position
    pub fn update(&self, node: NodeId, new_position: (f32, f32)) {
        self.insert(node, new_position);
    }

    /// Get the position of a node
    pub fn get_position(&self, node: NodeId) -> Option<(f32, f32)> {
        self.node_positions.get(&node).map(|p| *p)
    }

    /// Find nodes within a radius of a position
    pub fn nearby(&self, position: (f32, f32), radius: f32) -> Vec<NodeId> {
        let radius_sq = radius * radius;

        // Calculate which cells to check
        let cells_to_check = (radius / self.cell_size).ceil() as i32 + 1;
        let center_cell = self.cell_for(position);

        let mut result = Vec::new();

        for dx in -cells_to_check..=cells_to_check {
            for dy in -cells_to_check..=cells_to_check {
                let cell = (center_cell.0 + dx, center_cell.1 + dy);

                if let Some(nodes) = self.grid.get(&cell) {
                    for &node in nodes.iter() {
                        if let Some(node_pos) = self.node_positions.get(&node) {
                            let dist_sq = (node_pos.0 - position.0).powi(2)
                                + (node_pos.1 - position.1).powi(2);
                            if dist_sq <= radius_sq {
                                result.push(node);
                            }
                        }
                    }
                }
            }
        }

        result
    }

    /// Find nodes within a rectangular bounds
    pub fn in_bounds(&self, min: (f32, f32), max: (f32, f32)) -> Vec<NodeId> {
        let min_cell = self.cell_for(min);
        let max_cell = self.cell_for(max);

        let mut result = Vec::new();

        for cx in min_cell.0..=max_cell.0 {
            for cy in min_cell.1..=max_cell.1 {
                if let Some(nodes) = self.grid.get(&(cx, cy)) {
                    for &node in nodes.iter() {
                        if let Some(pos) = self.node_positions.get(&node) {
                            if pos.0 >= min.0 && pos.0 <= max.0 && pos.1 >= min.1 && pos.1 <= max.1
                            {
                                result.push(node);
                            }
                        }
                    }
                }
            }
        }

        result
    }

    /// Get the number of nodes in the index
    pub fn len(&self) -> usize {
        self.node_positions.len()
    }

    /// Check if the index is empty
    pub fn is_empty(&self) -> bool {
        self.node_positions.is_empty()
    }

    /// Clear all nodes from the index
    pub fn clear(&self) {
        self.grid.clear();
        self.node_positions.clear();
    }

    /// Get all nodes in the index
    pub fn all_nodes(&self) -> Vec<NodeId> {
        self.node_positions.iter().map(|r| *r.key()).collect()
    }
}

impl Default for SpatialIndex {
    fn default() -> Self {
        Self::new(100.0) // 100 meter cells by default
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insert_and_nearby() {
        let index = SpatialIndex::new(100.0);

        index.insert(NodeId(1), (50.0, 50.0));
        index.insert(NodeId(2), (60.0, 50.0));
        index.insert(NodeId(3), (200.0, 200.0));

        let nearby = index.nearby((50.0, 50.0), 50.0);
        assert_eq!(nearby.len(), 2);
        assert!(nearby.contains(&NodeId(1)));
        assert!(nearby.contains(&NodeId(2)));
        assert!(!nearby.contains(&NodeId(3)));
    }

    #[test]
    fn test_in_bounds() {
        let index = SpatialIndex::new(100.0);

        index.insert(NodeId(1), (50.0, 50.0));
        index.insert(NodeId(2), (150.0, 150.0));
        index.insert(NodeId(3), (250.0, 250.0));

        let in_bounds = index.in_bounds((0.0, 0.0), (200.0, 200.0));
        assert_eq!(in_bounds.len(), 2);
        assert!(in_bounds.contains(&NodeId(1)));
        assert!(in_bounds.contains(&NodeId(2)));
        assert!(!in_bounds.contains(&NodeId(3)));
    }

    #[test]
    fn test_remove() {
        let index = SpatialIndex::new(100.0);

        index.insert(NodeId(1), (50.0, 50.0));
        assert_eq!(index.len(), 1);

        index.remove(NodeId(1));
        assert_eq!(index.len(), 0);
        assert!(index.nearby((50.0, 50.0), 100.0).is_empty());
    }

    #[test]
    fn test_update() {
        let index = SpatialIndex::new(100.0);

        index.insert(NodeId(1), (50.0, 50.0));
        index.update(NodeId(1), (500.0, 500.0));

        // Should not be near old position
        assert!(index.nearby((50.0, 50.0), 50.0).is_empty());
        // Should be near new position
        assert_eq!(index.nearby((500.0, 500.0), 50.0), vec![NodeId(1)]);
    }

    #[test]
    fn test_get_position() {
        let index = SpatialIndex::new(100.0);

        index.insert(NodeId(1), (50.0, 75.0));

        let pos = index.get_position(NodeId(1));
        assert_eq!(pos, Some((50.0, 75.0)));

        let missing = index.get_position(NodeId(99));
        assert_eq!(missing, None);
    }

    #[test]
    fn test_cross_cell_nearby() {
        let index = SpatialIndex::new(100.0);

        // Place nodes across cell boundaries
        index.insert(NodeId(1), (99.0, 99.0)); // Edge of cell (0,0)
        index.insert(NodeId(2), (101.0, 101.0)); // Edge of cell (1,1)

        // Should find both within radius that crosses boundary
        let nearby = index.nearby((100.0, 100.0), 10.0);
        assert_eq!(nearby.len(), 2);
    }
}
