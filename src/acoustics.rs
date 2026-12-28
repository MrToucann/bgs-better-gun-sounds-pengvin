//! Distance physics, the Fibonacci ray probe geometry and the position-cached environment solver.

use std::collections::HashMap;
use std::sync::Arc;

pub const OPEN_CUTOFF_HZ: f32 = 20_000.0;
pub const UNDERWATER_CUTOFF_HZ: f32 = 450.0;
pub const SPEED_OF_SOUND_MPS: f32 = 343.0;
const REFERENCE_M: f32 = 5.0;

pub const MIN_RAYS: u32 = 24;
pub const MAX_RAYS: u32 = 96;
pub const MAX_RAY_M: f32 = 120.0;
/// Synchronous raycasts the script thread may spend in one tick, LOS rays included.
pub const MAX_SYNC_MISSES_PER_TICK: u32 = 50;
/// The part of the tick budget NPC shots may spend; the rest is left for the player.
pub const NPC_SYNC_MISSES_PER_TICK: u32 = 25;

/// 4 bands: 125, 500, 2000, 6000 Hz. Natural-log energy loss per meter.
pub const AIR_COEFF: [f32; 4] = [-0.0001, -0.0006, -0.003, -0.014];
/// `[abs_125, abs_500, abs_2000, abs_6000, scatter]`.
pub const MATERIALS: [[f32; 5]; 8] = [
    [0.04, 0.05, 0.07, 0.11, 0.35], // concrete / default
    [0.22, 0.20, 0.20, 0.24, 0.35], // brick / stucco
    [0.18, 0.15, 0.13, 0.18, 0.45], // wood
    [0.07, 0.07, 0.09, 0.14, 0.40], // metal
    [0.22, 0.10, 0.06, 0.07, 0.15], // glass
    [0.30, 0.50, 0.70, 0.85, 0.95], // foliage / fabric
    [0.04, 0.05, 0.08, 0.14, 0.40], // asphalt / stone
    [0.15, 0.35, 0.55, 0.70, 0.85], // dirt / grass / sand
];

pub const fn joaat(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let (mut hash, mut i) = (0_u32, 0);
    while i < bytes.len() {
        hash = hash.wrapping_add(bytes[i].to_ascii_lowercase() as u32);
        hash = hash.wrapping_add(hash << 10);
        hash ^= hash >> 6;
        i += 1;
    }
    hash = hash.wrapping_add(hash << 3);
    hash ^= hash >> 11;
    hash.wrapping_add(hash << 15)
}

macro_rules! hashes {
    ($($name:literal)*) => { &[$(const { joaat($name) }),*] };
}

/// Surface names per material index (index 0 is the fallback). GTA `materials.dat` naming;
/// not yet verified against the hashes this title returns.
const MATERIAL_NAMES: [(u8, &[u32]); 7] = [
    (1, hashes!("brick" "breeze_block" "plaster_solid" "plaster_brittle")),
    (2, hashes!("wood_solid_small" "wood_solid_medium" "wood_solid_large" "wood_solid_polished"
        "wood_floor_dusty" "wood_hollow_small" "wood_hollow_medium" "wood_hollow_large" "tree_bark")),
    (3, hashes!("metal_solid_small" "metal_solid_medium" "metal_solid_large" "metal_hollow_small"
        "metal_hollow_medium" "metal_hollow_large" "metal_chainlink_small" "metal_chainlink_large"
        "metal_corrugated_iron" "metal_grille" "metal_railing" "metal_duct" "car_metal")),
    (4, hashes!("glass_shoot_through" "glass_bulletproof" "glass_opaque" "perspex"
        "car_glass_weak" "car_glass_medium" "car_glass_strong")),
    (5, hashes!("bushes" "leaves" "twigs" "cloth" "carpet_solid" "foam" "hay")),
    (6, hashes!("tarmac" "tarmac_painted" "tarmac_pothole" "stone" "cobblestone" "marble"
        "paving_slab")),
    (7, hashes!("grass" "grass_long" "grass_short" "sand_loose" "sand_compact" "sand_wet" "soil"
        "clay_hard" "clay_soft" "dirt_track" "mud_hard" "mud_soft" "gravel_small" "gravel_large")),
];

/// Row of [`MATERIALS`] for a shape-test material hash.
pub fn material_index(hash: u32) -> u8 {
    MATERIAL_NAMES.iter().find(|(_, names)| names.contains(&hash)).map_or(0, |(index, _)| *index)
}

/// World position or direction (GTA axes: x east, y north, z up).
#[derive(Clone, Copy, Debug, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub fn distance(self, other: Self) -> f32 {
        (self - other).length()
    }

    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    /// Zero stays zero.
    pub fn normalized(self) -> Self {
        let length = self.length();
        if length > 1e-6 { self.scale(1.0 / length) } else { Self::default() }
    }

    fn cell(self, size: f32) -> [i32; 3] {
        [self.x, self.y, self.z].map(|v| (v / size).floor() as i32)
    }
}

impl std::ops::Add for Vec3 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl std::ops::Sub for Vec3 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

/// Ray `i` of an `n`-ray Fibonacci sphere (unit length).
pub fn fibonacci_dir(i: u32, n: u32) -> Vec3 {
    let z = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = i as f32 * 2.399_963_1;
    Vec3::new(phi.cos() * r, phi.sin() * r, z)
}

/// Inverse-distance rolloff from 5 m, faded to zero over the last 15% of `max_dist_m`.
pub fn distance_gain(dist_m: f32, max_dist_m: f32) -> f32 {
    distance_gain_with_rolloff(dist_m, 1.0, max_dist_m)
}

/// [`distance_gain`] with the menu's rolloff strength.
pub fn distance_gain_with_rolloff(dist_m: f32, rolloff: f32, max_dist_m: f32) -> f32 {
    let d = dist_m.max(REFERENCE_M);
    let inverse = (REFERENCE_M / (REFERENCE_M + rolloff * (d - REFERENCE_M))).powf(0.85);
    let t = ((max_dist_m - dist_m) / (0.15 * max_dist_m)).clamp(0.0, 1.0);
    inverse * t * t * (3.0 - 2.0 * t)
}

/// BGS's atmospheric low-pass: 20 kHz at the muzzle, falling smoothly with distance.
pub fn air_absorption_cutoff_hz(dist_m: f32, muffle_distance: f32) -> f32 {
    let loss = (dist_m.max(0.0) / 42.0).powf(1.25) * muffle_distance.max(0.0);
    (OPEN_CUTOFF_HZ / (loss + 1.0)).clamp(250.0, OPEN_CUTOFF_HZ)
}

/// Air, wall and water muffling combined.
pub fn combined_cutoff_hz(air_hz: f32, wall_hz: f32, underwater: bool) -> f32 {
    let cutoff = (air_hz * (wall_hz / OPEN_CUTOFF_HZ).min(1.0)).max(120.0);
    if underwater { cutoff.min(UNDERWATER_CUTOFF_HZ) } else { cutoff }
}

/// Propagation delay at 343 m/s and 48 kHz.
pub fn delay_samples(dist_m: f32) -> usize {
    delay_samples_at(dist_m, SPEED_OF_SOUND_MPS, 48_000)
}

pub fn delay_samples_at(dist_m: f32, speed_mps: f32, rate: u32) -> usize {
    (f64::from(dist_m.max(0.0)) / f64::from(speed_mps) * f64::from(rate)).round() as usize
}

#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub point: Vec3,
    pub normal: Vec3,
    /// Row of [`MATERIALS`].
    pub material: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub dir: Vec3,
    pub hit: Option<RayHit>,
}

/// The raw, cacheable result of one probe.
#[derive(Clone, Debug, Default)]
pub struct RayScene {
    /// Where the sphere rays started (the shooter's muzzle).
    pub origin: Vec3,
    /// Rays the game answered.
    pub rays: Vec<Ray>,
    /// Something stands between shooter and listener.
    pub blocked: bool,
}

impl RayScene {
    /// Nothing probed: open air.
    pub fn open(origin: Vec3) -> Self {
        Self { origin, ..Self::default() }
    }
}

/// A wall or facade that reflects the shot toward the listener.
#[derive(Clone, Copy, Debug)]
pub struct WallMirror {
    /// Total path shooter -> wall -> listener.
    pub dist_m: f32,
    /// World-space unit direction from the listener to the wall.
    pub dir: Vec3,
    pub normal: Vec3,
    pub bounce: u8,
    /// Amplitude relative to the direct sound, `0..=1`.
    pub gain: f32,
    pub material: u8,
    pub cutoff_hz: f32,
}

pub const MAX_MIRRORS: usize = 16;
/// Stored 2 ms histogram bins (about 1 s).
pub const DECAY_BINS: usize = 512;
const BIN_S: f32 = 0.002;
/// Bins integrated for RT60 (about 4 s).
const LATE_BINS: usize = 2_048;

#[derive(Clone, Debug)]
pub struct EnvironmentProfile {
    pub indoor: bool,
    /// Fraction of rays that hit nothing.
    pub openness: f32,
    /// Band energy escaping near the horizon.
    pub horizon: [f32; 4],
    /// Strongest first.
    pub mirrors: Vec<WallMirror>,
    /// Height of the shooter above the floor.
    pub ground_hit_m: Option<f32>,
    pub decay_bins: Vec<[f32; 4]>,
    pub rt60_s: f32,
    pub blocked: bool,
    pub wall_transmission_db: f32,
    pub wall_cutoff_hz: f32,
}

impl EnvironmentProfile {
    pub fn solve(scene: &RayScene, listener: Vec3, interior_id: i32) -> Self {
        let n = scene.rays.len();
        let weight = 1.0 / n.max(1) as f32;
        let misses = scene.rays.iter().filter(|r| r.hit.is_none()).count();
        let openness = if n == 0 { 1.0 } else { misses as f32 * weight };

        let mut horizon = [0.0; 4];
        for ray in scene.rays.iter().filter(|r| r.hit.is_none()) {
            if ray.dir.z > -0.05 && ray.dir.z < 0.40 {
                for (e, air) in horizon.iter_mut().zip(AIR_COEFF) {
                    *e += weight * (air * MAX_RAY_M).exp();
                }
            }
        }

        let direct_m = scene.origin.distance(listener).max(REFERENCE_M);
        let mut walls = Vec::new();
        let mut ground_hit_m: Option<f32> = None;
        let mut histogram = vec![[0.0_f32; 4]; LATE_BINS];
        // Energy arriving after the histogram ends.
        let mut remainder = [0.0_f32; 4];
        let mean_free_m = (scene
            .rays
            .iter()
            .filter_map(|r| r.hit)
            .map(|h| scene.origin.distance(h.point))
            .sum::<f32>()
            / (n - misses).max(1) as f32)
            .max(1.0);
        for hit in scene.rays.iter().filter_map(|r| r.hit) {
            let material = MATERIALS[usize::from(hit.material.min(7))];
            let reach = scene.origin.distance(hit.point);
            if hit.normal.z > 0.7 {
                let height = scene.origin.z - hit.point.z;
                if height > 0.0 {
                    ground_hit_m = Some(ground_hit_m.map_or(height, |h| h.min(height)));
                }
            } else if hit.normal.z.abs() <= 0.7 {
                let path = reach + hit.point.distance(listener);
                let gain = (direct_m / path.max(direct_m))
                    * (1.0 - material[2]).sqrt()
                    * (1.0 - 0.5 * material[4]);
                walls.push((
                    hit.normal.dot(hit.point),
                    WallMirror {
                        dist_m: path,
                        dir: (hit.point - listener).normalized(),
                        normal: hit.normal,
                        bounce: 1,
                        gain,
                        material: hit.material,
                        cutoff_hz: air_absorption_cutoff_hz(path, 1.0)
                            .min(OPEN_CUTOFF_HZ * (1.0 - material[3])),
                    },
                ));
            }
            // No extra rays: later orders follow one mean free path apart, losing energy to
            // the surface, the air and the openings. Distant surfaces return less.
            let spread = (REFERENCE_M / reach.max(REFERENCE_M)).powi(2);
            for b in 0..4 {
                let step = (1.0 - material[b]) * (AIR_COEFF[b] * mean_free_m).exp();
                let q = step * (1.0 - openness);
                let mut energy = weight * spread * step;
                let mut path = 2.0 * reach;
                while energy > 1e-9 {
                    let bin = (path / SPEED_OF_SOUND_MPS / BIN_S) as usize;
                    let Some(slot) = histogram.get_mut(bin) else {
                        remainder[b] += energy / (1.0 - q).max(1e-3);
                        break;
                    };
                    slot[b] += energy;
                    energy *= q;
                    path += mean_free_m;
                }
            }
        }

        // One mirror per plane: the shortest path stands for the whole wall.
        walls.sort_by(|a, b| b.1.gain.total_cmp(&a.1.gain));
        let mut planes: Vec<(f32, WallMirror)> = Vec::new();
        for (offset, wall) in walls {
            if planes.len() < MAX_MIRRORS
                && !planes
                    .iter()
                    .any(|(o, m)| m.normal.dot(wall.normal) > 0.9 && (o - offset).abs() < 2.0)
            {
                planes.push((offset, wall));
            }
        }

        let rt60_s = schroeder_rt60(&histogram, remainder);
        histogram.truncate(DECAY_BINS);
        let blocked = scene.blocked;
        Self {
            indoor: interior_id != 0 || openness < 0.05,
            openness,
            horizon,
            mirrors: planes.into_iter().map(|(_, m)| m).collect(),
            ground_hit_m,
            decay_bins: histogram,
            rt60_s,
            blocked,
            wall_transmission_db: if blocked { -9.0 } else { 0.0 },
            wall_cutoff_hz: if blocked { 2_500.0 } else { OPEN_CUTOFF_HZ },
        }
    }
}

/// Backward-integrates the mid bands and extrapolates the -5 to -25 dB slope to 60 dB.
fn schroeder_rt60(histogram: &[[f32; 4]], remainder: [f32; 4]) -> f32 {
    let mid = |e: &[f32; 4]| e[1] + e[2];
    let total = histogram.iter().map(mid).sum::<f32>() + mid(&remainder);
    if total <= 0.0 {
        return 0.08;
    }
    let (mut left, mut start) = (total, None);
    for (i, bin) in histogram.iter().enumerate() {
        left -= mid(bin);
        if start.is_none() && left <= total * 0.316_227_77 {
            start = Some(i);
        }
        if left <= total * 0.003_162_277_6 {
            return (3.0 * (i - start.unwrap_or(i)) as f32 * BIN_S).clamp(0.08, 4.0);
        }
    }
    4.0
}

/// Implemented over SHAPETEST natives.
pub trait RayProbe {
    /// `ray_count` sphere rays from `shooter`, plus one line of sight to `listener`.
    fn probe(&mut self, shooter: Vec3, listener: Vec3, ray_count: u32) -> RayScene;
}

/// The menu's budget within 24..=96, halved for distant shots.
pub fn adaptive_ray_count(budget: u32, dist_m: f32) -> u32 {
    let rays = budget.clamp(MIN_RAYS, MAX_RAYS);
    if dist_m > 100.0 { (rays / 2).max(MIN_RAYS) } else { rays }
}

type Key = ([i32; 3], [i32; 3], i32);

/// Keyed on shooter cell, listener cell and interior; player and NPC shots share it.
pub struct AcousticsCache {
    cells: HashMap<Key, (f64, Arc<RayScene>)>,
    pub cell_m: f32,
    pub ttl_s: f64,
    pub misses: u64,
}

impl Default for AcousticsCache {
    fn default() -> Self {
        Self { cells: HashMap::new(), cell_m: 3.0, ttl_s: 2.0, misses: 0 }
    }
}

impl AcousticsCache {
    fn key(&self, shooter: Vec3, listener: Vec3, interior_id: i32) -> Key {
        (shooter.cell(self.cell_m), listener.cell(self.cell_m), interior_id)
    }

    /// The live scene for these cells, without probing.
    pub fn cached(
        &self,
        shooter: Vec3,
        listener: Vec3,
        interior_id: i32,
        now_s: f64,
    ) -> Option<Arc<RayScene>> {
        let (at, scene) = self.cells.get(&self.key(shooter, listener, interior_id))?;
        (now_s - at <= self.ttl_s).then(|| Arc::clone(scene))
    }

    pub fn get_or_compute(
        &mut self,
        shooter: Vec3,
        listener: Vec3,
        interior_id: i32,
        now_s: f64,
        probe: impl FnOnce() -> RayScene,
    ) -> Arc<RayScene> {
        if let Some(scene) = self.cached(shooter, listener, interior_id, now_s) {
            return scene;
        }
        let key = self.key(shooter, listener, interior_id);
        let scene = Arc::new(probe());
        self.misses += 1;
        if self.cells.len() >= 256 {
            let ttl = self.ttl_s;
            self.cells.retain(|_, v| now_s - v.0 <= ttl);
            if self.cells.len() >= 256 {
                self.cells.clear();
            }
        }
        self.cells.insert(key, (now_s, Arc::clone(&scene)));
        scene
    }

    pub fn clear(&mut self) {
        self.cells.clear();
    }
}
