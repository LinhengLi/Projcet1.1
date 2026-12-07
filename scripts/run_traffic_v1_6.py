"""Generate regional arrivals and HEA satellite demand from local orbit data."""

import argparse
import csv
from contextlib import ExitStack
from datetime import datetime, timedelta
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from qv_sim.orbit import Sgp4Constellation, utc
from qv_sim.traffic import Burst, Region, demand_bits, hea_associations, normalized_profile

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def timestamp(value):
    return utc(datetime.fromisoformat(value))


def load_inputs(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    paths = {key: (config_path.parent / config[key]).resolve()
             for key in ("regions", "bursts", "orbits")}
    for key in ("grid_geometry", "population_provenance", "parameter_basis"):
        if key in config:
            paths[key] = (config_path.parent / config[key]).resolve()
    regions = []
    numeric = ("latitude_deg", "longitude_deg", "population", "terminals_per_person",
               "active_fraction", "user_ul_mbps", "west_deg", "south_deg", "east_deg",
               "north_deg", "area_km2", "population_coverage_fraction", "population_year")
    for row in read_csv(paths["regions"]):
        regions.append(Region(**{**row, **{key: float(row[key]) for key in numeric if key in row}}))
    if not regions or len({r.region_id for r in regions}) != len(regions):
        raise ValueError("Nonempty regions with unique IDs required")
    profiles = {key: normalized_profile(value) for key, value in config["profiles"].items()}
    for region in regions:
        if region.profile_id not in profiles:
            raise ValueError(f"Unknown profile for {region.region_id}")
    events = [Burst(row["event_id"], row["region_id"], timestamp(row["start_utc"]),
                    float(row["duration_seconds"]), float(row["amplitude_mbps"]))
              for row in read_csv(paths["bursts"])]
    if len({e.event_id for e in events}) != len(events):
        raise ValueError("Duplicate event IDs")
    if any(e.region_id not in {r.region_id for r in regions} for e in events):
        raise ValueError("Burst refers to unknown region")
    return config, paths, regions, profiles, events


def plot_checks(output, regions, elapsed, demand, burst, satellites):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    minutes = np.asarray(elapsed) / 60
    demand, burst = np.asarray(demand).T, np.asarray(burst).T
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), constrained_layout=True)
    image = axes[0].imshow(demand, aspect="auto", origin="lower",
                           interpolation="nearest",
                           extent=[0, minutes[-1] if minutes[-1] else 1, -.5, len(regions) - .5])
    stride = max(1, len(regions) // 12)
    axes[0].set_yticks(range(0, len(regions), stride), [r.region_id for r in regions[::stride]])
    axes[0].set_title("Population-weighted regional uplink demand")
    fig.colorbar(image, ax=axes[0], label="Mbps")
    groups = {}
    for index, region in enumerate(regions):
        groups.setdefault(region.study_area_id or region.region_id, []).append(index)
    for group, indices in groups.items():
        axes[1].plot(minutes, demand[indices].sum(axis=0), label=group)
        axes[1].plot(minutes, (demand[indices] - burst[indices]).sum(axis=0), linestyle="--", alpha=.5)
    axes[1].set_ylabel("Mbps")
    axes[1].set_title("Total demand and baseline (dashed)")
    axes[1].legend(ncol=3, fontsize=8)
    ranked = sorted(satellites, key=lambda sid: sum(satellites[sid].values()), reverse=True)[:5]
    for sid in ranked:
        axes[2].plot(minutes, [satellites[sid].get(k, 0) for k in range(len(minutes))], label=sid)
    axes[2].set_title("HEA feeder demand of top five satellites by arrived data")
    axes[2].set_ylabel("Mbps")
    if ranked:
        axes[2].legend(fontsize=8)
    for axis in axes:
        axis.set_xlabel("Elapsed UTC minutes")
    fig.savefig(output / "traffic_checks.png", dpi=160)
    plt.close(fig)


def run(config_path, output):
    config_path = config_path.resolve()
    config, paths, regions, profiles, events = load_inputs(config_path)
    start, end = timestamp(config["start_utc"]), timestamp(config["end_utc"])
    step = float(config["step_seconds"])
    scale = float(config["demand_scale"])
    mask = float(config["user_min_elevation_deg"])
    if config.get("satellite_output", "dense") not in ("dense", "sparse"):
        raise ValueError("satellite_output must be dense or sparse")
    if not math.isfinite(step) or step < 1e-6 or end <= start:
        raise ValueError("Positive step and time interval required")
    if not math.isfinite(scale) or scale < 0 or not math.isfinite(mask) or not 0 <= mask <= 90:
        raise ValueError("Invalid demand scale or elevation mask")
    constellation = Sgp4Constellation.from_file(paths["orbits"])
    # Avoid silently replacing earlier runs. An interrupted run remains marked running.
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "version": "V1.6", "status": "running", "config": config,
        "input_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest()
                         for key, path in {**paths, "config": config_path}.items()},
        "normalized_profiles": {key: value.tolist() for key, value in profiles.items()},
        "python": platform.python_version(),
        "packages": {key: importlib.metadata.version(key) for key in ("sgp4", "numpy", "tzdata")},
        "assumptions": [config.get("population_description", "synthetic population"),
                        "uplink conversion and time/burst parameters are explicit research assumptions",
                        "sufficient user uplink capacity for associated regions",
                        "HEA sampled at period start and held for that period",
                        "independent periods; no backlog or inter-satellite routing",
                        "no gateway filtering of user association or demand",
                        "UTC approximates UT1; existing qv_sim WGS84 geometry",
                        "local-hour profile uses periodic linear interpolation",
                        "rectangular bursts integrated by exact UTC overlap",
                        "demand_scale multiplies both baseline and burst",
                        "satellite CSV layout: " + config.get("satellite_output", "dense")],
    }
    meta_path = output / "metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    schemas = {
        "regional_demand": ["timestamp_utc", "region_id", "duration_seconds", "base_bits", "burst_bits", "demand_bits", "demand_total_mbps"],
        "region_satellite_association": ["timestamp_utc", "region_id", "satellite_id", "elevation_deg", "association_rule"],
        "satellite_feeder_demand": ["timestamp_utc", "satellite_id", "duration_seconds", "demand_bits", "required_feeder_downlink_mbps", "region_count"],
        "coverage_gaps": ["timestamp_utc", "region_id", "unassigned_bits", "unassigned_demand_mbps", "reason"],
        "conservation": ["timestamp_utc", "generated_bits", "assigned_bits", "unassigned_bits", "residual_bits"],
    }
    totals = {key: 0.0 for key in ("generated_bits", "assigned_bits", "unassigned_bits")}
    elapsed, demand_plot, burst_plot, sat_plot = [], [], [], {}
    switches = {r.region_id: 0 for r in regions}
    previous = {}
    max_residual, frames = 0.0, 0
    began = perf_counter()
    with ExitStack() as stack:
        writers = {}
        for name, columns in schemas.items():
            handle = stack.enter_context((output / f"{name}.csv").open("w", encoding="utf-8", newline=""))
            writers[name] = csv.writer(handle)
            writers[name].writerow(columns)
        time = start
        while time < end:
            stop = min(end, time + timedelta(seconds=step))
            duration = (stop - time).total_seconds()
            states = constellation.states_at(time)
            associations = hea_associations(regions, states, mask)
            loads = {state.satellite_id: 0.0 for state in states}
            counts = dict.fromkeys(loads, 0)
            generated, unassigned = [], []
            regional_rates, burst_rates = [], []
            for region, (sid, elevation) in zip(regions, associations):
                base, burst = demand_bits(region, profiles[region.profile_id], events, time, stop, scale)
                bits = base + burst
                generated.append(bits)
                rate, burst_rate = bits / duration / 1e6, burst / duration / 1e6
                regional_rates.append(rate)
                burst_rates.append(burst_rate)
                writers["regional_demand"].writerow([time.isoformat(), region.region_id, duration, base, burst, bits, rate])
                writers["region_satellite_association"].writerow([time.isoformat(), region.region_id, sid, elevation, "HEA"])
                if sid is None:
                    unassigned.append(bits)
                    writers["coverage_gaps"].writerow([time.isoformat(), region.region_id, bits, rate, "no_visible_satellite"])
                else:
                    loads[sid] += bits
                    counts[sid] += 1
                old = previous.get(region.region_id)
                if old is not None and sid is not None and old != sid:
                    switches[region.region_id] += 1
                previous[region.region_id] = sid
            assigned = math.fsum(loads.values())
            values = [math.fsum(generated), assigned, math.fsum(unassigned)]
            residual = values[0] - math.fsum(values[1:])
            if not math.isclose(values[0], math.fsum(values[1:]), rel_tol=1e-12, abs_tol=1e-3):
                raise RuntimeError("Demand conservation failed")
            max_residual = max(max_residual, abs(residual))
            writers["conservation"].writerow([time.isoformat(), *values, residual])
            for key, value in zip(totals, values):
                totals[key] += value
            for sid in sorted(loads):
                rate = loads[sid] / duration / 1e6
                if config.get("satellite_output", "dense") == "dense" or counts[sid] or rate:
                    writers["satellite_feeder_demand"].writerow([time.isoformat(), sid, duration, loads[sid], rate, counts[sid]])
                if rate:
                    sat_plot.setdefault(sid, {})[frames] = rate
            elapsed.append((time - start).total_seconds())
            demand_plot.append(regional_rates)
            burst_plot.append(burst_rates)
            frames += 1
            time = stop
    plot_checks(output, regions, elapsed, demand_plot, burst_plot, sat_plot)
    metadata.update(status="complete", summary={**totals, "periods": frames,
                    "satellite_count": len(loads), "max_conservation_residual_bits": max_residual,
                    "direct_satellite_switches": switches, "runtime_seconds": perf_counter() - began})
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/traffic_v1_6/config.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results/traffic_v1_6")
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
