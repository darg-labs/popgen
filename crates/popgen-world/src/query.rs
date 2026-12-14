//! WorldQuery trait implementation for World

use crate::{NodeType, World};
use async_trait::async_trait;
use popgen_core::{AgentId, NodeId};
use popgen_runtime::integration::{
    NodeInfo, PathSegment as RuntimePathSegment, WorldError as RuntimeWorldError,
    WorldPath as RuntimeWorldPath, WorldQuery,
};

#[async_trait]
impl WorldQuery for World {
    async fn get_node(&self, id: NodeId) -> Result<NodeInfo, RuntimeWorldError> {
        let node = self
            .graph()
            .get_node(id)
            .ok_or(RuntimeWorldError::NodeNotFound(id))?;

        Ok(NodeInfo {
            id: node.id,
            name: node.name.clone(),
            node_type: node.node_type.as_str().to_string(),
            position: node.position,
            capacity: node.capacity,
            current_occupancy: World::occupancy(self, id),
            connections: self
                .graph()
                .get_connections(id)
                .into_iter()
                .map(|(n, _)| n)
                .collect(),
            properties: node.properties.clone(),
        })
    }

    async fn find_path(
        &self,
        from: NodeId,
        to: NodeId,
    ) -> Result<RuntimeWorldPath, RuntimeWorldError> {
        let path =
            World::find_path(self, from, to).map_err(|_| RuntimeWorldError::NoPath { from, to })?;

        // Convert our WorldPath to runtime's WorldPath
        let segments: Vec<RuntimePathSegment> = path
            .segments
            .iter()
            .map(|s| RuntimePathSegment {
                from: s.from,
                to: s.to,
                cost: s.cost,
                travel_time: s.travel_time,
            })
            .collect();

        Ok(RuntimeWorldPath {
            nodes: path.nodes,
            segments,
            total_cost: path.total_cost,
            total_time: path.total_time,
        })
    }

    async fn agents_at(&self, location: NodeId) -> Result<Vec<AgentId>, RuntimeWorldError> {
        Ok(World::agents_at(self, location))
    }

    async fn nearby_nodes(
        &self,
        from: NodeId,
        max_distance: f32,
    ) -> Result<Vec<NodeId>, RuntimeWorldError> {
        Ok(World::nearby_nodes(self, from, max_distance))
    }

    async fn nodes_by_type(&self, node_type: &str) -> Result<Vec<NodeId>, RuntimeWorldError> {
        let nt = NodeType::from_str(node_type).ok_or_else(|| {
            RuntimeWorldError::QueryFailed(format!("Invalid node type: {}", node_type))
        })?;
        Ok(World::nodes_by_type(self, nt).to_vec())
    }

    async fn world_bounds(&self) -> Result<((f32, f32), (f32, f32)), RuntimeWorldError> {
        Ok(World::world_bounds(self))
    }

    async fn node_exists(&self, id: NodeId) -> bool {
        World::node_exists(self, id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EdgeType, NodeType as WorldNodeType};

    #[tokio::test]
    async fn test_world_query_get_node() {
        let mut world = World::new();
        let id = world.create_node("Test", WorldNodeType::Home, (10.0, 20.0));

        let info = WorldQuery::get_node(&world, id).await.unwrap();
        assert_eq!(info.id, id);
        assert_eq!(info.name, "Test");
        assert_eq!(info.node_type, "home");
        assert_eq!(info.position, (10.0, 20.0));
    }

    #[tokio::test]
    async fn test_world_query_find_path() {
        let mut world = World::new();
        let a = world.create_node("A", WorldNodeType::Road, (0.0, 0.0));
        let b = world.create_node("B", WorldNodeType::Road, (100.0, 0.0));
        world.connect(a, b, EdgeType::Walk).unwrap();

        let path = WorldQuery::find_path(&world, a, b).await.unwrap();
        assert_eq!(path.nodes.len(), 2);
        assert_eq!(path.nodes[0], a);
        assert_eq!(path.nodes[1], b);
    }

    #[tokio::test]
    async fn test_world_query_agents_at() {
        let mut world = World::new();
        let node = world.create_node("Place", WorldNodeType::Home, (0.0, 0.0));
        let agent = AgentId(uuid::Uuid::new_v4());

        world.place_agent(agent, node).unwrap();

        let agents = WorldQuery::agents_at(&world, node).await.unwrap();
        assert_eq!(agents, vec![agent]);
    }

    #[tokio::test]
    async fn test_world_query_nodes_by_type() {
        let mut world = World::new();
        world.create_node("Home1", WorldNodeType::Home, (0.0, 0.0));
        world.create_node("Home2", WorldNodeType::Home, (10.0, 0.0));
        world.create_node("Work", WorldNodeType::Workplace, (20.0, 0.0));

        let homes = WorldQuery::nodes_by_type(&world, "home").await.unwrap();
        assert_eq!(homes.len(), 2);

        let workplaces = WorldQuery::nodes_by_type(&world, "workplace")
            .await
            .unwrap();
        assert_eq!(workplaces.len(), 1);
    }

    #[tokio::test]
    async fn test_world_query_world_bounds() {
        let mut world = World::new();
        world.create_node("A", WorldNodeType::Road, (10.0, 20.0));
        world.create_node("B", WorldNodeType::Road, (100.0, 200.0));

        let (min, max) = WorldQuery::world_bounds(&world).await.unwrap();
        assert_eq!(min, (10.0, 20.0)); // Minimum of all node positions
        assert_eq!(max, (100.0, 200.0));
    }
}
