//! A* pathfinding algorithm

use super::{PathSegment, WorldPath};
use crate::error::{WorldError, WorldResult};
use crate::graph::WorldGraph;
use ordered_float::OrderedFloat;
use popgen_core::NodeId;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// State in the A* priority queue
#[derive(Debug, Clone, Eq, PartialEq)]
struct AStarState {
    /// F-score (g + h)
    f_score: Reverse<OrderedFloat<f32>>,
    /// Current node
    node: NodeId,
}

impl Ord for AStarState {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.f_score.cmp(&other.f_score)
    }
}

impl PartialOrd for AStarState {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Euclidean distance heuristic
pub fn euclidean_heuristic(graph: &WorldGraph, a: NodeId, b: NodeId) -> f32 {
    let pos_a = graph.get_node(a).map(|n| n.position).unwrap_or((0.0, 0.0));
    let pos_b = graph.get_node(b).map(|n| n.position).unwrap_or((0.0, 0.0));

    let dx = pos_a.0 - pos_b.0;
    let dy = pos_a.1 - pos_b.1;

    // Divide by walking speed to get estimated time
    (dx * dx + dy * dy).sqrt() / 1.4
}

/// A* pathfinding algorithm
///
/// Finds the shortest path from start to goal using A* with the given heuristic.
pub fn astar<H>(
    graph: &WorldGraph,
    start: NodeId,
    goal: NodeId,
    heuristic: H,
) -> WorldResult<WorldPath>
where
    H: Fn(&WorldGraph, NodeId, NodeId) -> f32,
{
    // Verify nodes exist
    if !graph.contains(start) {
        return Err(WorldError::NodeNotFound(start));
    }
    if !graph.contains(goal) {
        return Err(WorldError::NodeNotFound(goal));
    }

    // Same node - trivial path
    if start == goal {
        return Ok(WorldPath {
            nodes: vec![start],
            segments: vec![],
            total_cost: 0.0,
            total_time: 0.0,
        });
    }

    // G-score: cost from start to node
    let mut g_score: HashMap<NodeId, f32> = HashMap::new();
    g_score.insert(start, 0.0);

    // Came-from map for path reconstruction
    let mut came_from: HashMap<NodeId, (NodeId, f32, f32)> = HashMap::new();

    // Priority queue
    let mut open_set = BinaryHeap::new();
    open_set.push(AStarState {
        f_score: Reverse(OrderedFloat(heuristic(graph, start, goal))),
        node: start,
    });

    // Closed set to avoid revisiting
    let mut closed: HashMap<NodeId, ()> = HashMap::new();

    while let Some(current) = open_set.pop() {
        let current_node = current.node;

        // Found the goal
        if current_node == goal {
            return Ok(reconstruct_path(start, goal, came_from, graph));
        }

        // Skip if already processed
        if closed.contains_key(&current_node) {
            continue;
        }
        closed.insert(current_node, ());

        let current_g = g_score[&current_node];

        // Explore neighbors
        for (neighbor, weight) in graph.get_connections(current_node) {
            if closed.contains_key(&neighbor) {
                continue;
            }

            let tentative_g = current_g + weight.cost();

            let is_better = match g_score.get(&neighbor) {
                Some(&existing_g) => tentative_g < existing_g,
                None => true,
            };

            if is_better {
                g_score.insert(neighbor, tentative_g);
                came_from.insert(neighbor, (current_node, weight.cost(), weight.travel_time));

                let f = tentative_g + heuristic(graph, neighbor, goal);
                open_set.push(AStarState {
                    f_score: Reverse(OrderedFloat(f)),
                    node: neighbor,
                });
            }
        }
    }

    // No path found
    Err(WorldError::NoPath {
        from: start,
        to: goal,
    })
}

/// Reconstruct path from came_from map
fn reconstruct_path(
    start: NodeId,
    goal: NodeId,
    came_from: HashMap<NodeId, (NodeId, f32, f32)>,
    _graph: &WorldGraph,
) -> WorldPath {
    let mut nodes = vec![goal];
    let mut segments = Vec::new();
    let mut current = goal;

    while current != start {
        if let Some(&(prev, cost, travel_time)) = came_from.get(&current) {
            segments.push(PathSegment {
                from: prev,
                to: current,
                cost,
                travel_time,
            });
            nodes.push(prev);
            current = prev;
        } else {
            break;
        }
    }

    // Reverse to get path from start to goal
    nodes.reverse();
    segments.reverse();

    WorldPath::new(nodes, segments)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{EdgeType, EdgeWeight, NodeType, WorldNode};

    fn create_test_graph() -> WorldGraph {
        let mut graph = WorldGraph::new();

        // Create a simple grid:
        // 0 -- 1 -- 2
        // |    |    |
        // 3 -- 4 -- 5
        // |    |    |
        // 6 -- 7 -- 8

        for i in 0..9 {
            let x = (i % 3) as f32 * 100.0;
            let y = (i / 3) as f32 * 100.0;
            let node = WorldNode::new(NodeId(i), format!("Node_{}", i), NodeType::Road, (x, y));
            graph.add_node(node);
        }

        // Add horizontal edges
        for row in 0..3 {
            for col in 0..2 {
                let from = NodeId(row * 3 + col);
                let to = NodeId(row * 3 + col + 1);
                let weight = EdgeWeight::from_distance(100.0, EdgeType::Walk);
                graph.add_edge_bidirectional(from, to, weight).unwrap();
            }
        }

        // Add vertical edges
        for row in 0..2 {
            for col in 0..3 {
                let from = NodeId(row * 3 + col);
                let to = NodeId((row + 1) * 3 + col);
                let weight = EdgeWeight::from_distance(100.0, EdgeType::Walk);
                graph.add_edge_bidirectional(from, to, weight).unwrap();
            }
        }

        graph
    }

    #[test]
    fn test_same_node() {
        let graph = create_test_graph();
        let path = astar(&graph, NodeId(0), NodeId(0), euclidean_heuristic).unwrap();

        assert_eq!(path.nodes.len(), 1);
        assert_eq!(path.total_cost, 0.0);
    }

    #[test]
    fn test_adjacent_nodes() {
        let graph = create_test_graph();
        let path = astar(&graph, NodeId(0), NodeId(1), euclidean_heuristic).unwrap();

        assert_eq!(path.nodes.len(), 2);
        assert_eq!(path.nodes[0], NodeId(0));
        assert_eq!(path.nodes[1], NodeId(1));
    }

    #[test]
    fn test_diagonal_path() {
        let graph = create_test_graph();
        let path = astar(&graph, NodeId(0), NodeId(8), euclidean_heuristic).unwrap();

        // Should find a path (not necessarily shortest in terms of nodes)
        assert!(path.nodes.len() >= 3);
        assert_eq!(path.start(), Some(NodeId(0)));
        assert_eq!(path.end(), Some(NodeId(8)));
    }

    #[test]
    fn test_no_path() {
        let mut graph = WorldGraph::new();

        // Create two disconnected nodes
        let node1 = WorldNode::new(NodeId(0), "A", NodeType::Home, (0.0, 0.0));
        let node2 = WorldNode::new(NodeId(1), "B", NodeType::Home, (100.0, 0.0));
        graph.add_node(node1);
        graph.add_node(node2);

        let result = astar(&graph, NodeId(0), NodeId(1), euclidean_heuristic);
        assert!(matches!(result, Err(WorldError::NoPath { .. })));
    }

    #[test]
    fn test_node_not_found() {
        let graph = create_test_graph();

        let result = astar(&graph, NodeId(99), NodeId(0), euclidean_heuristic);
        assert!(matches!(result, Err(WorldError::NodeNotFound(_))));
    }
}
