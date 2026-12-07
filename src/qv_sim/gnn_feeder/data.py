"""Frame preparation, sparse graphs and full physical reward evaluation."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import run_feeder_openloop_v1_5 as physics
from qv_sim.feeder import feeder_rates

CACHE_VERSION = 1


def read_script(path):
    return json.loads(path.read_text(encoding="utf-8-sig").split(" = ", 1)[1].strip().rstrip(";"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


class Scenario:
    def __init__(self, config, cache):
        self.config = config
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.data = read_script(ROOT / "可视化页面/v1_17/combined-data.js")
        self.scene = physics.Scene()
        self.model = json.loads((ROOT / "可视化页面/v1_5/data/config.json").read_text(encoding="utf-8"))["model"]
        self.rate_model = json.loads((ROOT / "experiments/feeder_v1_8/config.json").read_text(encoding="utf-8"))["rate_model"]
        self.noise = physics.K * 398 * 1e8
        self.fractions = np.array([1., .5, .25])
        self.limit = np.tile([10 ** ((-164 if w["bandwidth_hz"] == 40000 else -150) / 10)
                              for w in self.model["windows"]], 3)
        identity = hashlib.sha256()
        for name in ["可视化页面/v1_17/combined-data.js",
                     "可视化页面/v1_5/data/config.json",
                     "scripts/run_feeder_openloop_v1_5.py",
                     "em-situational-system-main/em-situational-system-main/data/scenarios/three_constellations.json"]:
            identity.update((ROOT / name).read_bytes())
        identity.update(json.dumps(config, sort_keys=True).encode())
        identity.update(Path(__file__).read_bytes())
        for index in range(720):
            identity.update((ROOT / f"可视化页面/v1_5/data/input_{index:03d}.json.gz").read_bytes())
            identity.update((ROOT / f"results/feeder_v1_17/frame_{index:03d}.json").read_bytes())
        self.fingerprint = identity.hexdigest()
        manifest = self.cache / "manifest.json"
        expected = {"version": CACHE_VERSION, "fingerprint": self.fingerprint}
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != expected:
            raise ValueError("Cache inputs changed. Select a new --cache directory.")
        atomic_json(manifest, expected)

    def slot(self, index):
        with gzip.open(ROOT / f"可视化页面/v1_5/data/input_{index:03d}.json.gz", "rt", encoding="utf-8") as stream:
            slot = json.load(stream)
        keep = [i for i, link in enumerate(slot["links"]) if link["constellation_id"] == "starlink"]
        links = [slot["links"][i] for i in keep]
        positions = {sid: np.asarray(p) for sid, p in slot["positions_ecef_m"].items()}
        return slot, links, positions, np.array(slot["channels"])[keep]

    def prepare(self, index):
        destination = self.cache / f"frame_{index:03d}.npz"
        if destination.exists():
            return
        slot, links, positions, channels = self.slot(index)
        n = len(links)
        frozen = self.data["frames"][index]
        assert frozen["timestamp"] == slot["timestamp"] and frozen["active"] == n
        ids = [link["satellite_id"] for link in links]
        gateway_names = sorted({link["gateway_id"] for link in links})
        gateways = np.array([gateway_names.index(link["gateway_id"]) for link in links])
        demand = np.zeros(n)
        area = np.full(n, -1)
        id_index = {sid: i for i, sid in enumerate(ids)}
        for satellite in frozen["satellites"]:
            if satellite["id"] in id_index:
                i = id_index[satellite["id"]]
                assert len(satellite["areas"]) == 1
                demand[i] = satellite["demand_gbps"]
                area[i] = satellite["areas"][0]
        graph_power = physics.exact_ngso(links, positions, self.scene.ground, self.scene.normal,
                                        np.full(n, 3.5), self.model["tx_half_width_deg"], self.model["rx_diameter_m"])
        np.fill_diagonal(graph_power, 0)
        edge_set = set()
        k = min(self.config["graph"]["interference_top_k_per_receiver"], n - 1)
        for victim in range(n):
            candidates = np.argpartition(graph_power[victim], -k)[-k:] if k else []
            for source in candidates:
                if graph_power[victim, source] > 0:
                    edge_set.add((int(source), victim))
                    edge_set.add((victim, int(source)))
        for gateway in np.unique(gateways):
            members = np.flatnonzero(gateways == gateway)
            edge_set.update((int(i), int(j)) for i in members for j in members if i != j)
        edges = np.array(sorted(edge_set), dtype=np.int64).T
        if not edge_set:
            edges = np.empty((2, 0), dtype=np.int64)
        edge_base = np.stack([
            np.log10(np.maximum(graph_power[edges[1], edges[0]] / self.noise, 1e-12)).clip(-12, 8) / 12,
            (gateways[edges[0]] == gateways[edges[1]]).astype(float)
        ], axis=1).astype(np.float32)
        signal = np.empty((n, 8))
        epfd = np.empty((n, 8, 90), dtype=np.float64)
        receiver = self.data["receiver"]
        gid = receiver["id"]
        protected = next(link for link in slot["protected_links"] if link["gateway_id"] == gid)
        # Narrow physical evaluations provide per-source contributions in every reference condition.
        for channel in range(8):
            full = physics.exact_ngso(links, positions, self.scene.ground, self.scene.normal,
                                     np.full(n, channel), self.model["tx_half_width_deg"], self.model["rx_diameter_m"])
            signal[:, channel] = np.diag(full) / self.noise
            del full
            contributions = physics.epfd_windows(
                sources=[positions[l["satellite_id"]] for l in links],
                targets=[self.scene.ground[l["gateway_id"]] for l in links],
                receivers=[self.scene.ground[gid]], boresights=[positions[protected["satellite_id"]]],
                normals=[self.scene.normal[gid]], carrier_centers_hz=np.full(n, 17.85e9 + 1e8 * channel),
                carrier_bandwidths_hz=1e8, tx_powers_w=10 ** 1.2,
                windows=self.model["windows"], diameters_m=[1, 2, 5],
                tx_half_width_deg=self.model["tx_half_width_deg"])["epfd_w_m2_by_source"]
            epfd[:, channel, :] = contributions[:, 0].reshape(90, n).T / self.limit
        base = np.column_stack([
            demand / 5,
            np.log10(np.maximum(signal, 1e-12)).clip(-12, 8) / 12,
            np.log10(np.maximum(epfd.max(axis=2), 1e-12)).clip(-12, 8) / 12,
            np.bincount(gateways)[gateways] / 8
        ]).astype(np.float32)
        teacher_file = ROOT / f"results/feeder_v1_17/frame_{index:03d}.json"
        teacher = np.array(json.loads(teacher_file.read_text(encoding="utf-8"))["channels"])
        if teacher.shape != (n,):
            raise ValueError("CTS teacher link order or count differs from the frozen input.")
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, ids=np.array(ids), gateways=gateways, edges=edges,
                                edge_base=edge_base, base=base, signal=signal, epfd=epfd,
                                demand=demand, area=area, teacher=teacher, original=channels)
        os.replace(temporary, destination)

    def load(self, index):
        path = self.cache / f"frame_{index:03d}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path}. Run prepare for this frame first.")
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    def evaluate(self, index, frame, actions, elapsed=0, previous=None):
        slot, links, positions, _ = self.slot(index)
        n = len(links)
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != (n,) or np.any(actions < 0) or np.any(actions > 24):
            raise ValueError("Expected one valid action per reference link.")
        active = actions != 24
        channels = actions // 3
        fractions = np.zeros(n)
        fractions[active] = self.fractions[actions[active] % 3]
        ratio = np.zeros(n)
        capacities = np.zeros(n)
        for channel in range(8):
            members = np.flatnonzero(active & (channels == channel))
            if not len(members):
                continue
            selected = [links[i] for i in members]
            power = physics.exact_ngso(selected, positions, self.scene.ground, self.scene.normal,
                                      np.full(len(members), channel), self.model["tx_half_width_deg"],
                                      self.model["rx_diameter_m"]) * fractions[members][None, :]
            signal = np.diag(power).copy()
            np.fill_diagonal(power, 0)
            interference = power.sum(axis=1)
            ratio[members] = interference / self.noise
            rates, _, _ = feeder_rates(signal / (self.noise + interference), 1e8, self.rate_model)
            capacities[members] = rates / 1e9
        failed = int(np.count_nonzero(active & (ratio > 10 ** (-12.2 / 10))))
        service_fraction = max(0, 1 - elapsed / 10)
        delivered = np.minimum(frame["demand"], capacities * service_fraction)
        regional = np.bincount(frame["area"][frame["area"] >= 0],
                               weights=delivered[frame["area"] >= 0], minlength=4)
        total_demand = sum(self.data["frames"][index]["offered"])
        satisfaction = float(regional.sum() / total_demand) if total_demand else 0
        switches = [int(action != previous[sid][0]) for sid, action in zip(frame["ids"], actions)
                    if previous is not None and sid in previous]
        unavailability = (int(np.count_nonzero(~active)) + failed) / n
        objective = self.config["objective"]
        reward = (objective["delivered_business_fraction"] * satisfaction
                  - objective["fixed_denominator_link_unavailability_penalty"] * unavailability
                  - objective["switching_fraction_penalty"] * (float(np.mean(switches)) if switches else 0))
        peak = np.zeros(90)
        for i in np.flatnonzero(active):
            peak += frame["epfd"][i, channels[i]] * fractions[i]
        if peak.max() > 1 - self.config["execution"]["epfd_budget_margin_fraction"] + 1e-9:
            raise AssertionError("EPFD budget violation")
        for gateway in np.unique(frame["gateways"]):
            assigned = channels[active & (frame["gateways"] == gateway)]
            if len(assigned) != len(np.unique(assigned)):
                raise AssertionError("Gateway channel collision")
        metrics = dict(frame=index, timestamp=slot["timestamp"], active=int(active.sum()), reference_links=n,
                       failed=failed, failure_rate=failed / int(active.sum()) if active.any() else None,
                       unavailability=unavailability, satisfaction=satisfaction, reward=reward,
                       delivered_gbps=regional.tolist(), offered_gbps=self.data["frames"][index]["offered"],
                       epfd_peak_ratio=float(peak.max()), suspended=int(np.count_nonzero(~active)),
                       elapsed_seconds=elapsed, service_fraction=service_fraction)
        return metrics, {sid: (int(action), float(value)) for sid, action, value in zip(frame["ids"], actions, ratio)}
