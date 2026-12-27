use bytetrack_rs::{BYTETracker, ByteTrackConfig};
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};

fn generate_frames(num_objects: usize, num_frames: usize, dense: bool) -> Vec<Vec<[f64; 5]>> {
    let mut frames = Vec::with_capacity(num_frames);
    for frame in 0..num_frames {
        let mut dets = Vec::with_capacity(num_objects);
        #[allow(clippy::cast_precision_loss)]
        let t = frame as f64;
        for i in 0..num_objects {
            #[allow(clippy::cast_precision_loss)]
            let idx = i as f64;
            let (x0, y0) = if dense {
                ((idx % 10.0) * 18.0, (idx / 10.0).floor() * 24.0)
            } else {
                ((idx % 20.0) * 80.0, (idx / 20.0).floor() * 120.0)
            };
            let x1 = x0 + t * 2.5;
            let y1 = y0 + t * 1.0;
            dets.push([x1, y1, x1 + 40.0, y1 + 80.0, 0.85]);
        }
        frames.push(dets);
    }
    frames
}

fn bench_tracker(c: &mut Criterion) {
    let mut group = c.benchmark_group("bytetrack_update");
    for num_objects in [20, 50, 100, 200] {
        let frames = generate_frames(num_objects, 60, false);
        group.bench_with_input(
            BenchmarkId::new("sparse", num_objects),
            &frames,
            |b, frames| {
                let mut tracker = BYTETracker::new(ByteTrackConfig::default());
                let mut idx = 0;
                b.iter(|| {
                    let tracks = tracker.update(black_box(&frames[idx]), None, None);
                    black_box(tracks);
                    idx = (idx + 1) % frames.len();
                });
            },
        );
    }

    let dense_frames = generate_frames(50, 60, true);
    group.bench_function("dense_crowd_50", |b| {
        let mut tracker = BYTETracker::new(ByteTrackConfig::default());
        let mut idx = 0;
        b.iter(|| {
            let tracks = tracker.update(black_box(&dense_frames[idx]), None, None);
            black_box(tracks);
            idx = (idx + 1) % dense_frames.len();
        });
    });
    group.finish();
}

criterion_group!(benches, bench_tracker);
criterion_main!(benches);
