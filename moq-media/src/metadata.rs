//! Per-frame capture-wall-clock metadata over a dedicated MoQ track.
//!
//! True end-to-end (capture → remote display) latency requires the receiver
//! to know when the sender captured each frame. The video wire format
//! (`moq_mux::container::Frame`) carries only `{ timestamp, payload, keyframe }`
//! and cannot be extended without forking `moq-mux`, so the capture wall-clock
//! is shipped on a separate, tiny MoQ track named [`META_TRACK_NAME`].
//!
//! The sender writes one 16-byte frame per encoded video frame:
//! `[pts_ms: u64 LE][capture_wall_ms: u64 LE]`. The receiver subscribes to the
//! meta track, rebuilds a `pts → capture_wall` map, and the video decode loop
//! resolves each incoming `MediaPacket`'s `pts` to its capture wall-clock.
//!
//! Wire format is a fixed 16-byte binary (two little-endian `u64`s), chosen
//! over a serializer to avoid new dependencies and per-frame allocation
//! overhead.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use moq_lite::{Track, TrackConsumer, TrackProducer};
use tracing::{debug, warn};

/// Default track name for the capture-wall-clock metadata track.
pub const META_TRACK_NAME: &str = "meta";

/// Priority for the metadata track. Matches video (1 = highest) so meta frames
/// are delivered with the same urgency as the video they annotate.
pub const META_PRIORITY: u8 = 1;

/// Returns the [`Track`] descriptor for the capture-wall-clock metadata track.
pub fn meta_track() -> Track {
    Track {
        name: META_TRACK_NAME.to_string(),
        priority: META_PRIORITY,
    }
}

/// Shared `pts_ms → capture_wall_ms` map populated by the meta subscriber and
/// read by the video decode loop.
pub type CaptureWallMap = Arc<Mutex<HashMap<u64, u64>>>;

/// Creates an empty map.
pub fn new_capture_wall_map() -> CaptureWallMap {
    Arc::new(Mutex::new(HashMap::new()))
}

/// Records a `pts → capture_wall` association, pruning stale entries so the map
/// stays bounded over long calls.
///
/// Entries whose capture time is older than [`PRUNE_AGE`] are dropped; if the
/// map still exceeds [`PRUNE_CAP`] the oldest by capture time are removed.
pub fn record_capture_wall(map: &CaptureWallMap, pts_ms: u64, capture_wall_ms: u64) {
    let Ok(mut guard) = map.lock() else {
        return;
    };
    guard.insert(pts_ms, capture_wall_ms);

    const PRUNE_AGE: u64 = 15_000;
    const PRUNE_CAP: usize = 1_024;

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(capture_wall_ms);

    if guard.len() > PRUNE_CAP {
        // Remove entries older than PRUNE_AGE first.
        guard.retain(|_, &mut wall| now.saturating_sub(wall) <= PRUNE_AGE);
        // If still too large, drop the oldest by capture time.
        if guard.len() > PRUNE_CAP {
            let mut entries: Vec<(u64, u64)> = guard.iter().map(|(&k, &v)| (v, k)).collect();
            entries.sort_by_key(|&(wall, _)| wall);
            let excess = guard.len() - PRUNE_CAP;
            for (_, pts) in entries.into_iter().take(excess) {
                guard.remove(&pts);
            }
        }
    }
}

/// Encodes `(pts_ms, capture_wall_ms)` into the fixed 16-byte wire format.
fn encode(pts_ms: u64, capture_wall_ms: u64) -> [u8; 16] {
    let mut buf = [0u8; 16];
    buf[0..8].copy_from_slice(&pts_ms.to_le_bytes());
    buf[8..16].copy_from_slice(&capture_wall_ms.to_le_bytes());
    buf
}

/// Decodes the fixed 16-byte wire format back into `(pts_ms, capture_wall_ms)`.
///
/// Returns `None` for malformed (too-short) frames.
fn decode(data: &[u8]) -> Option<(u64, u64)> {
    if data.len() < 16 {
        return None;
    }
    let pts = u64::from_le_bytes(data[0..8].try_into().unwrap());
    let wall = u64::from_le_bytes(data[8..16].try_into().unwrap());
    Some((pts, wall))
}

/// Publishes capture-wall-clock metadata on the meta track.
///
/// Owned by the publish side; one [`write`](MetadataPublisher::write) call per
/// encoded video frame. Cloning yields another handle to the same track.
#[derive(Clone)]
pub struct MetadataPublisher {
    // `write_frame` requires `&mut self` on `TrackProducer`, but the publisher
    // is shared (`Clone`d into each encoder pipeline) and written through
    // `&self`, so it is guarded by a `Mutex`. Contention is negligible (one
    // tiny frame per encoded video frame).
    track: Arc<Mutex<TrackProducer>>,
}

impl MetadataPublisher {
    /// Creates a publisher from a meta track producer.
    pub fn new(track: TrackProducer) -> Self {
        Self {
            track: Arc::new(Mutex::new(track)),
        }
    }
}

impl std::fmt::Debug for MetadataPublisher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetadataPublisher").finish_non_exhaustive()
    }
}

impl MetadataPublisher {
    /// Writes one `(pts_ms, capture_wall_ms)` record for an encoded frame.
    ///
    /// Errors are logged and swallowed by callers — a lost metadata frame only
    /// means the receiver can't compute end-to-end latency for that one frame.
    pub fn write(&self, pts_ms: u64, capture_wall_ms: u64) -> anyhow::Result<()> {
        let buf = encode(pts_ms, capture_wall_ms);
        let mut guard = self
            .track
            .lock()
            .map_err(|e| anyhow::anyhow!("metadata track lock poisoned: {e}"))?;
        guard
            .write_frame(Bytes::from(buf.to_vec()))
            .map_err(|e| anyhow::anyhow!("metadata publish failed: {e}"))?;
        Ok(())
    }
}

/// Subscribes to capture-wall-clock metadata on the meta track.
///
/// Not `Clone` (a subscription is a single consumer); the receiver creates one
/// and drains it into a [`CaptureWallMap`].
#[derive(derive_more::Debug)]
pub struct MetadataSubscriber {
    #[debug(skip)]
    track: TrackConsumer,
}

impl MetadataSubscriber {
    /// Creates a subscriber from a meta track consumer.
    pub fn new(track: TrackConsumer) -> Self {
        Self { track }
    }

    /// Waits for the next metadata record.
    ///
    /// Returns `None` when the track ends (peer left or broadcast closed), or
    /// when a frame is malformed.
    pub async fn next(&mut self) -> Option<(u64, u64)> {
        let mut group = match self.track.next_group().await {
            Ok(Some(g)) => g,
            Ok(None) => {
                debug!("metadata track ended");
                return None;
            }
            Err(e) => {
                warn!("metadata track error: {e:#}");
                return None;
            }
        };

        match group.read_frame().await {
            Ok(Some(frame)) => decode(frame.as_ref()),
            Ok(None) => None,
            Err(e) => {
                warn!("metadata frame read error: {e:#}");
                None
            }
        }
    }

    /// Drains the subscription into `map` until the track ends.
    ///
    /// Intended to run on a background task; per-record errors are logged and
    /// skipped so a single bad frame doesn't abort the whole stream.
    pub async fn run(mut self, map: CaptureWallMap) {
        while let Some((pts, wall)) = self.next().await {
            record_capture_wall(&map, pts, wall);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_roundtrip() {
        let buf = encode(12345, 1_700_000_000_123);
        assert_eq!(decode(&buf), Some((12345, 1_700_000_000_123)));
        assert_eq!(decode(&buf[..8]), None);
    }

    #[tokio::test]
    async fn roundtrip_over_track() {
        let producer = TrackProducer::new(meta_track());
        let consumer = producer.consume();

        let publisher = MetadataPublisher::new(producer);
        let mut subscriber = MetadataSubscriber::new(consumer);

        publisher.write(100, 9_000).unwrap();
        publisher.write(200, 9_100).unwrap();

        let (pts1, wall1) = subscriber.next().await.unwrap();
        assert_eq!((pts1, wall1), (100, 9_000));
        let (pts2, wall2) = subscriber.next().await.unwrap();
        assert_eq!((pts2, wall2), (200, 9_100));
    }
}
