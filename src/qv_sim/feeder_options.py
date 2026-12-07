"""Finite offline feeder-plan checks; not an online scheduling algorithm."""
from collections import defaultdict
import math


def displaced_site(latitude,longitude,distance_km,bearing_deg):
    """WGS84 geodesic destination for predeclared reference-point sampling."""
    from pyproj import Geod
    if not all(math.isfinite(v) for v in (latitude,longitude,distance_km,bearing_deg)) or distance_km<0:
        raise ValueError('Invalid reference displacement')
    lon,lat,_=Geod(ellps='WGS84').fwd(longitude,latitude,bearing_deg,distance_km*1000)
    return float(lat),float(lon)


def plan_resource_errors(carriers,resources,channel_cap):
    """Validate the whole plan, including unchanged background transmissions."""
    satellites=defaultdict(list);gateways=defaultdict(list);errors=[]
    total=10**(resources['tx_power_per_active_satellite_dbw']/10)
    for c in carriers:
        satellites[c['satellite_id']].append(c);gateways[c['gateway_id']].append(c)
        if not isinstance(c['channel'],int) or not 0<=c['channel']<resources['subchannels']:errors.append('channel_domain')
        if not math.isfinite(c['tx_power_w']) or c['tx_power_w']<=0:errors.append('power_domain')
    for group in satellites.values():
        if len({c['gateway_id'] for c in group})>1:errors.append('multiple_gateways_per_satellite')
        if len(group)>channel_cap:errors.append('satellite_channel_cap')
        if len({c['channel'] for c in group})!=len(group):errors.append('duplicate_satellite_channel')
        if sum(c['tx_power_w'] for c in group)>total*(1+1e-12):errors.append('satellite_power_cap')
    for group in gateways.values():
        if len({c['satellite_id'] for c in group})>resources['max_active_links_per_gateway']:errors.append('gateway_tracking_cap')
        if len({c['channel'] for c in group})!=len(group):errors.append('gateway_channel_conflict')
    return sorted(set(errors))
