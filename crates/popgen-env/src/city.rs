//! A seeded grid city on the `popgen-world` road graph, shared by the spatial
//! tasks ([`crate::spatial`] and [`crate::commute`]).
//!
//! The city is a `cols × rows` lattice of road intersections built with
//! [`popgen_world::World`]: every `arterial_every`-th row and column is an
//! arterial (`EdgeType::Drive`, faster), the rest are side streets
//! (`EdgeType::Walk`). A seeded fraction of side-street segments can be
//! removed (keeping the graph connected) to make irregular layouts. Edge
//! weights are free-flow travel times in **ticks**, and routes come from
//! `popgen_world::astar` with an admissible heuristic.
//!
//! The four districts are the quadrants of the lattice; each has a hub, the
//! intersection nearest its centre.

use popgen_core::NodeId;
use popgen_world::{astar, EdgeType, EdgeWeight, NodeType, World, WorldGraph};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Number of districts (lattice quadrants). Fixed so that observation sizes do
/// not depend on the map.
pub const N_DISTRICTS: usize = 4;

/// Movement directions in action order: north (row − 1), east (column + 1),
/// south (row + 1), west (column − 1).
pub const DIRECTIONS: [&str; 4] = ["north", "east", "south", "west"];

/// City generator settings.
#[derive(Clone, Debug, PartialEq)]
pub struct CityConfig {
    /// Intersections per row.
    pub cols: usize,
    /// Intersections per column.
    pub rows: usize,
    /// Block length in metres (spacing of intersections).
    pub block: f32,
    /// Rows and columns whose index is a multiple of this are arterials.
    pub arterial_every: usize,
    /// Free-flow ticks to traverse one arterial block.
    pub arterial_ticks: u32,
    /// Free-flow ticks to traverse one side-street block.
    pub street_ticks: u32,
    /// Fraction of side-street segments removed (seeded; connectivity kept).
    pub drop_streets: f32,
}

impl CityConfig {
    /// Check the settings are usable.
    pub fn validate(&self) -> Result<(), String> {
        if self.cols < 2 || self.rows < 2 {
            return Err("a city needs at least 2 x 2 intersections".into());
        }
        if self.arterial_every == 0 || self.arterial_ticks == 0 || self.street_ticks == 0 {
            return Err("arterial_every, arterial_ticks and street_ticks must be positive".into());
        }
        if !(0.0..1.0).contains(&self.drop_streets) {
            return Err("drop_streets must be in [0, 1)".into());
        }
        if self.block <= 0.0 {
            return Err("block must be positive".into());
        }
        Ok(())
    }
}

/// One directed road segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirEdge {
    /// Start node (index into the city's nodes).
    pub from: usize,
    /// End node.
    pub to: usize,
    /// True for an arterial (`EdgeType::Drive`).
    pub arterial: bool,
    /// Free-flow traversal time in ticks.
    pub ticks: u32,
    /// Direction index ([`DIRECTIONS`]) of travel.
    pub dir: usize,
}

/// A generated city. Nodes are indexed `0..n_nodes()` in row-major order, and
/// node `i` is `NodeId(i)` in the underlying [`World`].
pub struct City {
    /// The configuration it was built from.
    pub cfg: CityConfig,
    /// The `popgen-world` road graph.
    pub world: World,
    /// Directed edges.
    pub edges: Vec<DirEdge>,
    /// Outgoing edge index by node and direction.
    pub out: Vec<[Option<usize>; 4]>,
    /// Incoming edge indices by node.
    pub incoming: Vec<Vec<usize>>,
    /// District (0..4) of every node.
    pub district: Vec<usize>,
    /// Hub node of every district.
    pub hubs: [usize; N_DISTRICTS],
    /// Nodes of every district.
    pub district_nodes: [Vec<usize>; N_DISTRICTS],
    route_cache: HashMap<(usize, usize), Vec<usize>>,
}

impl City {
    /// Build a city. `rng` is only used when `drop_streets > 0`.
    pub fn build(cfg: &CityConfig, rng: &mut StdRng) -> Result<Self, String> {
        cfg.validate()?;
        let (cols, rows) = (cfg.cols, cfg.rows);
        let n = cols * rows;
        let mut world = World::new();
        for i in 0..n {
            let (c, r) = (i % cols, i / cols);
            let id = world.create_node(
                format!("Road_{c}_{r}"),
                NodeType::Road,
                (c as f32 * cfg.block, r as f32 * cfg.block),
            );
            debug_assert_eq!(id, NodeId(i as u64));
        }
        // Undirected segments (a, b, arterial).
        let mut segs: Vec<(usize, usize, bool)> = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let i = r * cols + c;
                if c + 1 < cols {
                    segs.push((i, i + 1, r % cfg.arterial_every == 0));
                }
                if r + 1 < rows {
                    segs.push((i, i + cols, c % cfg.arterial_every == 0));
                }
            }
        }
        if cfg.drop_streets > 0.0 {
            let mut streets: Vec<usize> = (0..segs.len()).filter(|&k| !segs[k].2).collect();
            streets.shuffle(rng);
            let target = (streets.len() as f32 * cfg.drop_streets).round() as usize;
            let mut keep = vec![true; segs.len()];
            let mut dropped = 0;
            for k in streets {
                if dropped >= target {
                    break;
                }
                keep[k] = false;
                if connected(n, &segs, &keep) {
                    dropped += 1;
                } else {
                    keep[k] = true;
                }
            }
            segs = segs
                .into_iter()
                .zip(keep)
                .filter_map(|(s, k)| k.then_some(s))
                .collect();
        }
        let mut edges = Vec::new();
        let mut out = vec![[None; 4]; n];
        let mut incoming = vec![Vec::new(); n];
        for &(a, b, arterial) in &segs {
            let ticks = if arterial {
                cfg.arterial_ticks
            } else {
                cfg.street_ticks
            };
            let kind = if arterial {
                EdgeType::Drive
            } else {
                EdgeType::Walk
            };
            world
                .add_edge_bidirectional(
                    NodeId(a as u64),
                    NodeId(b as u64),
                    EdgeWeight::new(cfg.block, ticks as f32, kind),
                )
                .map_err(|e| e.to_string())?;
            for (from, to) in [(a, b), (b, a)] {
                let dir = direction(cols, from, to);
                let k = edges.len();
                edges.push(DirEdge {
                    from,
                    to,
                    arterial,
                    ticks,
                    dir,
                });
                out[from][dir] = Some(k);
                incoming[to].push(k);
            }
        }
        let district: Vec<usize> = (0..n)
            .map(|i| {
                let (c, r) = (i % cols, i / cols);
                usize::from(c >= cols / 2) + 2 * usize::from(r >= rows / 2)
            })
            .collect();
        let mut district_nodes: [Vec<usize>; N_DISTRICTS] = Default::default();
        for (i, &d) in district.iter().enumerate() {
            district_nodes[d].push(i);
        }
        let mut hubs = [0; N_DISTRICTS];
        for d in 0..N_DISTRICTS {
            let nodes = &district_nodes[d];
            let (sx, sy) = nodes.iter().fold((0.0f32, 0.0f32), |(x, y), &i| {
                (x + (i % cols) as f32, y + (i / cols) as f32)
            });
            let (cx, cy) = (sx / nodes.len() as f32, sy / nodes.len() as f32);
            hubs[d] = *nodes
                .iter()
                .min_by(|&&a, &&b| {
                    let da = ((a % cols) as f32 - cx).powi(2) + ((a / cols) as f32 - cy).powi(2);
                    let db = ((b % cols) as f32 - cx).powi(2) + ((b / cols) as f32 - cy).powi(2);
                    da.total_cmp(&db).then(a.cmp(&b))
                })
                .expect("every district has nodes");
        }
        Ok(Self {
            cfg: cfg.clone(),
            world,
            edges,
            out,
            incoming,
            district,
            hubs,
            district_nodes,
            route_cache: HashMap::new(),
        })
    }

    /// Number of intersections.
    pub fn n_nodes(&self) -> usize {
        self.cfg.cols * self.cfg.rows
    }

    /// Position of a node in metres.
    pub fn pos(&self, node: usize) -> (f32, f32) {
        (
            (node % self.cfg.cols) as f32 * self.cfg.block,
            (node / self.cfg.cols) as f32 * self.cfg.block,
        )
    }

    /// Width and height in metres.
    pub fn size(&self) -> (f32, f32) {
        (
            (self.cfg.cols - 1) as f32 * self.cfg.block,
            (self.cfg.rows - 1) as f32 * self.cfg.block,
        )
    }

    /// Euclidean distance between two nodes in blocks.
    pub fn dist_blocks(&self, a: usize, b: usize) -> f32 {
        let (ax, ay) = ((a % self.cfg.cols) as f32, (a / self.cfg.cols) as f32);
        let (bx, by) = ((b % self.cfg.cols) as f32, (b / self.cfg.cols) as f32);
        ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt()
    }

    /// The free-flow fastest route from `from` to `to` (node list including
    /// both ends), from `popgen_world::astar`. Cached.
    pub fn route(&mut self, from: usize, to: usize) -> Vec<usize> {
        if let Some(r) = self.route_cache.get(&(from, to)) {
            return r.clone();
        }
        // Admissible: no block is faster than an arterial block.
        let per_metre = self.cfg.arterial_ticks.min(self.cfg.street_ticks) as f32 / self.cfg.block;
        let h = move |g: &WorldGraph, a: NodeId, b: NodeId| {
            let pa = g.get_node(a).map(|n| n.position).unwrap_or((0.0, 0.0));
            let pb = g.get_node(b).map(|n| n.position).unwrap_or((0.0, 0.0));
            ((pa.0 - pb.0).powi(2) + (pa.1 - pb.1).powi(2)).sqrt() * per_metre * 0.999
        };
        let path = astar(
            self.world.graph(),
            NodeId(from as u64),
            NodeId(to as u64),
            h,
        )
        .map(|p| p.nodes.iter().map(|n| n.0 as usize).collect())
        .unwrap_or_else(|_| vec![from]);
        self.route_cache.insert((from, to), path.clone());
        path
    }

    /// The directed edge from `a` to the adjacent node `b`, if any.
    pub fn edge_between(&self, a: usize, b: usize) -> Option<usize> {
        self.out[a]
            .iter()
            .flatten()
            .copied()
            .find(|&e| self.edges[e].to == b)
    }

    /// Cost-to-go to `dest` from every node, where traversing edge `e` costs
    /// `cost(e)` ticks (Dijkstra over incoming edges; `u32::MAX` if
    /// unreachable).
    pub fn cost_to_go(&self, dest: usize, cost: impl Fn(usize) -> u32) -> Vec<u32> {
        let n = self.n_nodes();
        let mut dist = vec![u32::MAX; n];
        let mut heap = BinaryHeap::new();
        dist[dest] = 0;
        heap.push(Reverse((0u32, dest)));
        while let Some(Reverse((d, v))) = heap.pop() {
            if d > dist[v] {
                continue;
            }
            for &e in &self.incoming[v] {
                let u = self.edges[e].from;
                let nd = d.saturating_add(cost(e));
                if nd < dist[u] {
                    dist[u] = nd;
                    heap.push(Reverse((nd, u)));
                }
            }
        }
        dist
    }
}

fn direction(cols: usize, from: usize, to: usize) -> usize {
    if to + cols == from {
        0
    } else if to == from + 1 {
        1
    } else if to == from + cols {
        2
    } else {
        3
    }
}

fn connected(n: usize, segs: &[(usize, usize, bool)], keep: &[bool]) -> bool {
    let mut adj = vec![Vec::new(); n];
    for (k, &(a, b, _)) in segs.iter().enumerate() {
        if keep[k] {
            adj[a].push(b);
            adj[b].push(a);
        }
    }
    let mut seen = vec![false; n];
    let mut stack = vec![0];
    seen[0] = true;
    let mut count = 1;
    while let Some(u) = stack.pop() {
        for &v in &adj[u] {
            if !seen[v] {
                seen[v] = true;
                count += 1;
                stack.push(v);
            }
        }
    }
    count == n
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn cfg(drop: f32) -> CityConfig {
        CityConfig {
            cols: 6,
            rows: 5,
            block: 100.0,
            arterial_every: 3,
            arterial_ticks: 2,
            street_ticks: 4,
            drop_streets: drop,
        }
    }

    #[test]
    fn lattice_has_the_expected_shape() {
        let city = City::build(&cfg(0.0), &mut StdRng::seed_from_u64(0)).unwrap();
        assert_eq!(city.n_nodes(), 30);
        // 5 rows x 5 horizontal + 6 columns x 4 vertical segments, both ways.
        assert_eq!(city.edges.len(), 2 * (5 * 5 + 6 * 4));
        assert_eq!(city.world.edge_count(), city.edges.len());
        for d in 0..N_DISTRICTS {
            assert_eq!(city.district[city.hubs[d]], d);
        }
    }

    #[test]
    fn routes_are_fastest_and_match_dijkstra() {
        let mut city = City::build(&cfg(0.25), &mut StdRng::seed_from_u64(3)).unwrap();
        for (a, b) in [(0, 29), (7, 22), (5, 24), (13, 13)] {
            let route = city.route(a, b);
            assert_eq!(*route.first().unwrap(), a);
            assert_eq!(*route.last().unwrap(), b);
            let cost: u32 = route
                .windows(2)
                .map(|w| city.edges[city.edge_between(w[0], w[1]).unwrap()].ticks)
                .sum();
            let ctg = city.cost_to_go(b, |e| city.edges[e].ticks);
            assert_eq!(cost, ctg[a], "A* route from {a} to {b} is not the fastest");
        }
    }

    #[test]
    fn dropping_streets_keeps_the_city_connected() {
        for seed in 0..20 {
            let city = City::build(&cfg(0.4), &mut StdRng::seed_from_u64(seed)).unwrap();
            let ctg = city.cost_to_go(0, |e| city.edges[e].ticks);
            assert!(ctg.iter().all(|&d| d < u32::MAX));
        }
    }
}
