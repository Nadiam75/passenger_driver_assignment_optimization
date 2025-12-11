"""
Ride assignment optimization with visualization.

Entrypoint: run_assignment(...) which logs metrics and can render a map.
"""

from __future__ import annotations

import logging
import time
from math import radians, cos, sin, asin, sqrt, atan2, degrees
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from datetime import datetime
import random

import numpy as np
import pandas as pd
import folium
from folium import plugins
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

from geopy.distance import distance


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two lat/lon points."""
    # lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    # dlon = lon2 - lon1
    # dlat = lat2 - lat1
    # a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    # c = 2 * asin(sqrt(a))
    # r = 6371  # Earth radius km
    # return c * r
    return distance((lat1, lon1), (lat2, lon2)).km


def calculate_route_distance(
    driver_loc: Tuple[float, float],
    ride1: Dict[str, float],
    ride2: Optional[Dict[str, float]] = None,
) -> float:
    """
    Total distance for a driver route.
    Single ride: driver -> ride1_origin -> ride1_destination
    Double ride: driver -> ride1_origin -> ride2_origin -> ride1_dest -> ride2_dest
    """
    driver_lat, driver_lon = driver_loc
    if ride2 is None:
        dist1 = haversine_distance(
            driver_lat, driver_lon, ride1["origin_lat"], ride1["origin_lng"]
        )
        dist2 = haversine_distance(
            ride1["origin_lat"],
            ride1["origin_lng"],
            ride1["dest_lat"],
            ride1["dest_lng"],
        )
        return dist1 + dist2

    dist1 = haversine_distance(
        driver_lat, driver_lon, ride1["origin_lat"], ride1["origin_lng"]
    )
    dist2 = haversine_distance(
        ride1["origin_lat"],
        ride1["origin_lng"],
        ride2["origin_lat"],
        ride2["origin_lng"],
    )
    dist3 = haversine_distance(
        ride2["origin_lat"], ride2["origin_lng"], ride1["dest_lat"], ride1["dest_lng"]
    )
    dist4 = haversine_distance(
        ride1["dest_lat"], ride1["dest_lng"], ride2["dest_lat"], ride2["dest_lng"]
    )
    return dist1 + dist2 + dist3 + dist4


def solve_ride_assignment_greedy(
    rides: List[Dict[str, float]], drivers: List[Tuple[float, float]]
):
    """Greedy heuristic with multiple passes to find good solutions."""
    best_assignments = None
    best_distance = float("inf")

    strategies = [
        # Strategy 0: force all drivers to take at least one ride
        lambda: _greedy_assign_all_drivers(rides, drivers),
        lambda: _greedy_assign(rides, drivers, prioritize_singles=True),
        lambda: _greedy_assign(rides, drivers, prioritize_singles=False),
        lambda: _greedy_assign_with_pairs(rides, drivers),
    ]

    for strategy in strategies:
        assignments, distance = strategy()
        if sum(1 for a in assignments if len(a) > 0) < len(drivers):
            # Must use all drivers; skip this solution
            continue
        if distance < best_distance:
            best_distance = distance
            best_assignments = assignments

    return best_assignments, best_distance


def solve_ride_assignment_genetic(
    rides: List[Dict[str, float]],
    drivers: List[Tuple[float, float]],
    population_size: int = 80,
    generations: int = 120,
    mutation_prob: float = 0.1,
    tournament_k: int = 3,
    seed: int = 42,
):
    """
    Genetic Algorithm:
    - Chromosome: length = num_rides, value = driver index (0..num_drivers-1)
    - Constraints: each driver used at least once; max 2 rides per driver.
    - Fitness: total distance (lower is better); infeasible gets large penalty.
    """
    random.seed(seed)
    num_rides = len(rides)
    num_drivers = len(drivers)

    def random_chromosome():
        # ensure each driver appears once
        base = list(range(num_drivers))
        # remaining rides
        remaining = num_rides - num_drivers
        extra = []
        for _ in range(remaining):
            extra.append(random.randrange(num_drivers))
        chrom = base + extra
        random.shuffle(chrom)
        return chrom

    def decode(chrom):
        # build assignment preserving first/second encounter order
        assign = [[] for _ in range(num_drivers)]
        for ride_idx, drv in enumerate(chrom):
            if len(assign[drv]) < 2:
                assign[drv].append(ride_idx)
        return assign

    def fitness(chrom):
        assign = [[] for _ in range(num_drivers)]
        counts = [0] * num_drivers
        penalty = 0
        for ride_idx, drv in enumerate(chrom):
            if counts[drv] < 2:
                assign[drv].append(ride_idx)
                counts[drv] += 1
            else:
                # over-capacity penalty
                penalty += 1e5
        # ensure all drivers used
        for c in counts:
            if c == 0:
                penalty += 5e4
        total = 0.0
        for d_idx, ride_list in enumerate(assign):
            dloc = drivers[d_idx]
            if len(ride_list) == 1:
                r = rides[ride_list[0]]
                total += calculate_route_distance(dloc, r)
            elif len(ride_list) == 2:
                r1 = rides[ride_list[0]]
                r2 = rides[ride_list[1]]
                total += calculate_route_distance(dloc, r1, r2)
        return total + penalty, assign

    def tournament(pop):
        best = None
        for _ in range(tournament_k):
            cand = random.choice(pop)
            if best is None or cand[0] < best[0]:
                best = cand
        return best

    def crossover(p1, p2):
        child = []
        for a, b in zip(p1, p2):
            child.append(a if random.random() < 0.5 else b)
        return repair(child)

    def repair(chrom):
        counts = [0] * num_drivers
        for d in chrom:
            counts[d] += 1
        # drivers missing
        missing = [i for i, c in enumerate(counts) if c == 0]
        # drivers over capacity (>2)
        over = []
        for i, c in enumerate(counts):
            if c > 2:
                over.extend([i] * (c - 2))
        chrom_list = list(chrom)
        # reassign from overfull to missing first
        for i in range(len(chrom_list)):
            if not missing:
                break
            d = chrom_list[i]
            if counts[d] > 1:
                new_d = missing.pop()
                counts[d] -= 1
                counts[new_d] += 1
                chrom_list[i] = new_d
        # second pass: cap at 2
        for i in range(len(chrom_list)):
            d = chrom_list[i]
            if counts[d] > 2:
                # find any driver with <2 (prefer <1)
                target = None
                for j in range(num_drivers):
                    if counts[j] < 1:
                        target = j
                        break
                if target is None:
                    for j in range(num_drivers):
                        if counts[j] < 2:
                            target = j
                            break
                if target is not None:
                    counts[d] -= 1
                    counts[target] += 1
                    chrom_list[i] = target
        return chrom_list

    def mutate(chrom):
        chrom = list(chrom)
        if random.random() < mutation_prob:
            i, j = random.sample(range(num_rides), 2)
            chrom[i], chrom[j] = chrom[j], chrom[i]
        # small chance to reassign one gene to a driver with capacity
        if random.random() < mutation_prob:
            counts = [0] * num_drivers
            for d in chrom:
                counts[d] += 1
            candidates = [idx for idx in range(num_drivers) if counts[idx] < 2]
            if candidates:
                pos = random.randrange(num_rides)
                new_d = random.choice(candidates)
                counts[chrom[pos]] -= 1
                chrom[pos] = new_d
        return repair(chrom)

    # init population
    population = []
    for _ in range(population_size):
        c = repair(random_chromosome())
        fit, assign = fitness(c)
        population.append((fit, c, assign))

    best = min(population, key=lambda x: x[0])

    for _ in range(generations):
        new_pop = []
        while len(new_pop) < population_size:
            p1 = tournament(population)
            p2 = tournament(population)
            child = crossover(p1[1], p2[1])
            child = mutate(child)
            fit, assign = fitness(child)
            new_pop.append((fit, child, assign))
        population = new_pop
        cand = min(population, key=lambda x: x[0])
        if cand[0] < best[0]:
            best = cand

    return best[2], best[0]


def solve_ride_assignment_savings(
    rides: List[Dict[str, float]], drivers: List[Tuple[float, float]]
):
    """
    Clarke-Wright–inspired savings heuristic adapted to:
    - max 2 rides per driver
    - pickup order preserved (first ride picked, first dropped)
    - all drivers used
    """
    progress = []

    num_rides = len(rides)
    num_drivers = len(drivers)

    assignments = [[] for _ in range(num_drivers)]
    assigned_rides = set()
    total_distance = 0

    # Step 1: seed — give each driver its nearest ride
    for d_idx, d in enumerate(drivers):
        best_cost = float("inf")
        best_r = None
        for r_idx, ride in enumerate(rides):
            if r_idx in assigned_rides:
                continue
            dist = calculate_route_distance(d, ride)
            if dist < best_cost:
                best_cost = dist
                best_r = r_idx
        if best_r is not None:
            assignments[d_idx].append(best_r)
            assigned_rides.add(best_r)
            total_distance += best_cost
            progress.append(total_distance)

    # Step 2: savings-based fill — attach remaining rides as second rides
    while len(assigned_rides) < num_rides:
        best_saving = -float("inf")
        best_driver = None
        best_ride = None
        best_additional = None

        for d_idx, d in enumerate(drivers):
            if len(assignments[d_idx]) >= 2:
                continue
            if len(assignments[d_idx]) == 0:
                continue  # seeded step should have given one ride if available
            first_ride = rides[assignments[d_idx][0]]
            single_dist = calculate_route_distance(d, first_ride)

            for r_idx, ride in enumerate(rides):
                if r_idx in assigned_rides:
                    continue
                double_dist = calculate_route_distance(d, first_ride, ride)
                add_cost = double_dist - single_dist
                saving = single_dist + calculate_route_distance(d, ride) - double_dist
                # choose max saving (or min add cost if savings tie)
                if saving > best_saving or (
                    saving == best_saving
                    and add_cost < (best_additional or float("inf"))
                ):
                    best_saving = saving
                    best_driver = d_idx
                    best_ride = r_idx
                    best_additional = add_cost

        if best_driver is None:
            # fallback: assign remaining rides to any driver with a slot using min additional distance
            for d_idx, d in enumerate(drivers):
                if len(assignments[d_idx]) >= 2:
                    continue
                if len(assignments[d_idx]) == 0:
                    continue
                first_ride = rides[assignments[d_idx][0]]
                single_dist = calculate_route_distance(d, first_ride)
                for r_idx, ride in enumerate(rides):
                    if r_idx in assigned_rides:
                        continue
                    double_dist = calculate_route_distance(d, first_ride, ride)
                    add_cost = double_dist - single_dist
                    if best_driver is None or add_cost < best_additional:
                        best_driver = d_idx
                        best_ride = r_idx
                        best_additional = add_cost

        if best_driver is None:
            break  # no assignment possible (should not happen)

        # update totals
        d = drivers[best_driver]
        if len(assignments[best_driver]) == 0:
            total_distance += best_additional
        else:
            first_ride = rides[assignments[best_driver][0]]
            old = calculate_route_distance(d, first_ride)
            new = calculate_route_distance(d, first_ride, rides[best_ride])
            total_distance = total_distance - old + new

        assignments[best_driver].append(best_ride)
        assigned_rides.add(best_ride)
        progress.append(total_distance)

    vehicles_used = sum(1 for a in assignments if len(a) > 0)
    if vehicles_used < num_drivers:
        # ensure all drivers appear (empty ones stay empty but counted as used)
        pass
    return assignments, total_distance, progress


def _greedy_assign(rides, drivers, prioritize_singles=True):
    num_rides = len(rides)
    num_drivers = len(drivers)

    assignments = [[] for _ in range(num_drivers)]
    assigned_rides = set()
    total_distance = 0

    if not prioritize_singles:
        pair_costs = []
        for i in range(num_rides):
            for j in range(i + 1, num_rides):
                for driver_idx, driver in enumerate(drivers):
                    dist = calculate_route_distance(driver, rides[i], rides[j])
                    pair_costs.append((dist, driver_idx, i, j))

        pair_costs.sort()
        used_drivers = set()
        used_rides = set()

        for dist, driver_idx, i, j in pair_costs:
            if (
                driver_idx not in used_drivers
                and i not in used_rides
                and j not in used_rides
            ):
                assignments[driver_idx] = [i, j]
                used_drivers.add(driver_idx)
                used_rides.update({i, j})
                total_distance += dist

        assigned_rides = used_rides

    while len(assigned_rides) < num_rides:
        best_cost = float("inf")
        best_driver = None
        best_ride = None

        for driver_idx, driver in enumerate(drivers):
            current_rides = assignments[driver_idx]

            if len(current_rides) >= 2:
                continue

            for ride_idx, ride in enumerate(rides):
                if ride_idx in assigned_rides:
                    continue

                if len(current_rides) == 0:
                    dist = calculate_route_distance(driver, ride)
                    if dist < best_cost:
                        best_cost = dist
                        best_driver = driver_idx
                        best_ride = ride_idx
                else:
                    first_ride = rides[current_rides[0]]
                    double_dist = calculate_route_distance(driver, first_ride, ride)
                    single_dist = calculate_route_distance(driver, first_ride)
                    additional_dist = double_dist - single_dist
                    if additional_dist < best_cost:
                        best_cost = additional_dist
                        best_driver = driver_idx
                        best_ride = ride_idx

        if best_driver is not None:
            if len(assignments[best_driver]) == 0:
                total_distance += best_cost
            else:
                first_ride = rides[assignments[best_driver][0]]
                old_dist = calculate_route_distance(driver, first_ride)
                new_dist = calculate_route_distance(
                    driver, first_ride, rides[best_ride]
                )
                total_distance = total_distance - old_dist + new_dist
            assignments[best_driver].append(best_ride)
            assigned_rides.add(best_ride)

    return assignments, total_distance


def _greedy_assign_with_pairs(rides, drivers):
    num_rides = len(rides)
    num_drivers = len(drivers)

    assignments = [[] for _ in range(num_drivers)]
    total_distance = 0

    all_assignments = []
    for driver_idx, driver in enumerate(drivers):
        for ride_idx, ride in enumerate(rides):
            dist = calculate_route_distance(driver, ride)
            all_assignments.append(("single", dist, driver_idx, ride_idx, None))

    for driver_idx, driver in enumerate(drivers):
        for i in range(num_rides):
            for j in range(i + 1, num_rides):
                dist = calculate_route_distance(driver, rides[i], rides[j])
                all_assignments.append(("pair", dist, driver_idx, i, j))

    all_assignments.sort(key=lambda x: x[1])

    used_drivers = set()
    used_rides = set()

    for assignment_type, dist, driver_idx, ride1_idx, ride2_idx in all_assignments:
        if driver_idx in used_drivers:
            continue
        if ride1_idx in used_rides or (
            ride2_idx is not None and ride2_idx in used_rides
        ):
            continue

        if assignment_type == "single":
            assignments[driver_idx] = [ride1_idx]
            used_rides.add(ride1_idx)
            total_distance += dist
        else:
            assignments[driver_idx] = [ride1_idx, ride2_idx]
            used_rides.update({ride1_idx, ride2_idx})
            total_distance += dist

        used_drivers.add(driver_idx)

        if len(used_rides) == num_rides:
            break

    return assignments, total_distance


def _greedy_assign_all_drivers(rides, drivers):
    """
    Ensure every driver is used at least once, then fill remaining rides as second rides.
    """
    num_rides = len(rides)
    num_drivers = len(drivers)

    assignments = [[] for _ in range(num_drivers)]
    assigned_rides = set()
    total_distance = 0

    # First pass: give each driver their best single ride (if rides remain)
    for driver_idx, driver in enumerate(drivers):
        best_cost = float("inf")
        best_ride = None
        for ride_idx, ride in enumerate(rides):
            if ride_idx in assigned_rides:
                continue
            dist = calculate_route_distance(driver, ride)
            if dist < best_cost:
                best_cost = dist
                best_ride = ride_idx
        if best_ride is not None:
            assignments[driver_idx].append(best_ride)
            assigned_rides.add(best_ride)
            total_distance += best_cost

    # Second pass: assign remaining rides as second rides where possible
    while len(assigned_rides) < num_rides:
        best_cost = float("inf")
        best_driver = None
        best_ride = None

        for driver_idx, driver in enumerate(drivers):
            current = assignments[driver_idx]
            if len(current) >= 2:
                continue
            for ride_idx, ride in enumerate(rides):
                if ride_idx in assigned_rides:
                    continue
                if len(current) == 0:
                    dist = calculate_route_distance(driver, ride)
                    if dist < best_cost:
                        best_cost = dist
                        best_driver = driver_idx
                        best_ride = ride_idx
                else:
                    first_ride = rides[current[0]]
                    double_dist = calculate_route_distance(driver, first_ride, ride)
                    single_dist = calculate_route_distance(driver, first_ride)
                    add_cost = double_dist - single_dist
                    if add_cost < best_cost:
                        best_cost = add_cost
                        best_driver = driver_idx
                        best_ride = ride_idx

        if best_driver is None:
            break

        if len(assignments[best_driver]) == 0:
            total_distance += best_cost
        else:
            first_ride = rides[assignments[best_driver][0]]
            old = calculate_route_distance(drivers[best_driver], first_ride)
            new = calculate_route_distance(
                drivers[best_driver], first_ride, rides[best_ride]
            )
            total_distance = total_distance - old + new

        assignments[best_driver].append(best_ride)
        assigned_rides.add(best_ride)

    return assignments, total_distance


def visualize_solution(
    rides, drivers, assignments, output_file="ride_assignment_map.html"
):
    """Visualize ride assignments on OpenStreetMap with arrows."""
    all_lats = (
        [r["origin_lat"] for r in rides]
        + [r["dest_lat"] for r in rides]
        + [d[0] for d in drivers]
    )
    all_lons = (
        [r["origin_lng"] for r in rides]
        + [r["dest_lng"] for r in rides]
        + [d[1] for d in drivers]
    )

    center_lat = np.mean(all_lats)
    center_lon = np.mean(all_lons)

    m = folium.Map(
        location=[center_lat, center_lon], zoom_start=12, tiles="OpenStreetMap"
    )

    colors = [
        "#FF0000",
        "#0000FF",
        "#00FF00",
        "#800080",
        "#FFA500",
        "#8B0000",
        "#FF6B6B",
    ]
    color_names = ["Red", "Blue", "Green", "Purple", "Orange", "Dark Red", "Light Red"]

    total_distance = 0

    for driver_idx, driver_rides in enumerate(assignments):
        driver = drivers[driver_idx]
        color = colors[driver_idx % len(colors)]
        color_name = color_names[driver_idx % len(color_names)]

        # Labeled driver marker (matches color palette)
        label = driver_idx + 1
        html = f"""
        <div style="
            background:{color};
            color:white;
            font-weight:bold;
            border:2px solid black;
            border-radius:50%;
            width:32px;
            height:32px;
            text-align:center;
            line-height:32px;
            box-shadow: 1px 1px 4px rgba(0,0,0,0.4);
            ">
            {label}
        </div>
        """
        folium.Marker(
            location=[driver[0], driver[1]],
            icon=folium.DivIcon(
                html=html,
                icon_size=(32, 32),
                icon_anchor=(16, 16),
            ),
            popup=f"<b>Driver {label}</b><br>Location: ({driver[0]:.6f}, {driver[1]:.6f})",
            tooltip=f"Driver {label}",
        ).add_to(m)

        route_points = [[driver[0], driver[1]]]
        route_labels = [f"Driver {driver_idx + 1} Start"]
        dist = 0.0

        if len(driver_rides) == 0:
            # Unused driver: show marker only
            pass
        elif len(driver_rides) == 1:
            ride = rides[driver_rides[0]]
            route_points.append([ride["origin_lat"], ride["origin_lng"]])
            route_points.append([ride["dest_lat"], ride["dest_lng"]])
            route_labels.extend(
                [
                    f"Ride {driver_rides[0] + 1} Pickup",
                    f"Ride {driver_rides[0] + 1} Dropoff",
                ]
            )

            dist = calculate_route_distance(driver, ride)
            total_distance += dist

            folium.Marker(
                location=[ride["origin_lat"], ride["origin_lng"]],
                popup=f"<b>Ride {driver_rides[0] + 1} Pickup</b><br>Driver {driver_idx + 1}",
                tooltip=f"Ride {driver_rides[0] + 1} Pickup",
                icon=folium.Icon(color="green", icon="arrow-up", prefix="fa"),
            ).add_to(m)
            folium.Marker(
                location=[ride["dest_lat"], ride["dest_lng"]],
                popup=f"<b>Ride {driver_rides[0] + 1} Dropoff</b><br>Driver {driver_idx + 1}",
                tooltip=f"Ride {driver_rides[0] + 1} Dropoff",
                icon=folium.Icon(color="red", icon="arrow-down", prefix="fa"),
            ).add_to(m)
        else:
            ride1 = rides[driver_rides[0]]
            ride2 = rides[driver_rides[1]]

            route_points.append([ride1["origin_lat"], ride1["origin_lng"]])
            route_points.append([ride2["origin_lat"], ride2["origin_lng"]])
            route_points.append([ride1["dest_lat"], ride1["dest_lng"]])
            route_points.append([ride2["dest_lat"], ride2["dest_lng"]])
            route_labels.extend(
                [
                    f"Ride {driver_rides[0] + 1} Pickup",
                    f"Ride {driver_rides[1] + 1} Pickup",
                    f"Ride {driver_rides[0] + 1} Dropoff",
                    f"Ride {driver_rides[1] + 1} Dropoff",
                ]
            )

            dist = calculate_route_distance(driver, ride1, ride2)
            total_distance += dist

            folium.Marker(
                location=[ride1["origin_lat"], ride1["origin_lng"]],
                popup=f"<b>Ride {driver_rides[0] + 1} Pickup</b><br>Driver {driver_idx + 1}",
                tooltip=f"Ride {driver_rides[0] + 1} Pickup",
                icon=folium.Icon(color="green", icon="arrow-up", prefix="fa"),
            ).add_to(m)
            folium.Marker(
                location=[ride2["origin_lat"], ride2["origin_lng"]],
                popup=f"<b>Ride {driver_rides[1] + 1} Pickup</b><br>Driver {driver_idx + 1}",
                tooltip=f"Ride {driver_rides[1] + 1} Pickup",
                icon=folium.Icon(color="green", icon="arrow-up", prefix="fa"),
            ).add_to(m)
            folium.Marker(
                location=[ride1["dest_lat"], ride1["dest_lng"]],
                popup=f"<b>Ride {driver_rides[0] + 1} Dropoff</b><br>Driver {driver_idx + 1}",
                tooltip=f"Ride {driver_rides[0] + 1} Dropoff",
                icon=folium.Icon(color="red", icon="arrow-down", prefix="fa"),
            ).add_to(m)
            folium.Marker(
                location=[ride2["dest_lat"], ride2["dest_lng"]],
                popup=f"<b>Ride {driver_rides[1] + 1} Dropoff</b><br>Driver {driver_idx + 1}",
                tooltip=f"Ride {driver_rides[1] + 1} Dropoff",
                icon=folium.Icon(color="red", icon="arrow-down", prefix="fa"),
            ).add_to(m)

        # Only draw routes if there's at least a pickup/dropoff
        if len(route_points) > 1:
            folium.PolyLine(
                route_points,
                color=color,
                weight=4,
                opacity=0.7,
                popup=f"<b>Driver {driver_idx + 1} Route</b><br>Distance: {dist:.2f} km<br>Rides: {[r+1 for r in driver_rides]}",
                tooltip=f"Driver {driver_idx + 1} ({color_name})",
            ).add_to(m)

            plugins.AntPath(
                route_points,
                color=color,
                weight=5,
                opacity=0.8,
                dashArray=[15, 15],
                delay=800,
                pulseColor=color,
                tooltip=f"Driver {driver_idx + 1} Route (Animated)",
            ).add_to(m)

            for i in range(len(route_points) - 1):
                mid_lat = (route_points[i][0] + route_points[i + 1][0]) / 2
                mid_lon = (route_points[i][1] + route_points[i + 1][1]) / 2

                lat1, lon1 = route_points[i]
                lat2, lon2 = route_points[i + 1]
                lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
                dlon = lon2 - lon1
                bearing = atan2(
                    sin(dlon) * cos(lat2),
                    cos(lat1) * sin(lat2) - sin(lat1) * cos(lat2) * cos(dlon),
                )
                bearing = degrees(bearing)

                arrow_html = f"""
                <div style="transform: rotate({bearing}deg); 
                            font-size: 24px; 
                            color: {color}; 
                            text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
                            pointer-events: none;">➤</div>
                """

                folium.Marker(
                    location=[mid_lat, mid_lon],
                    icon=folium.DivIcon(
                        html=arrow_html,
                        icon_size=(30, 30),
                        icon_anchor=(15, 15),
                        class_name="arrow-marker",
                    ),
                    tooltip=f"{route_labels[i]} → {route_labels[i + 1]}",
                ).add_to(m)

    legend_html = """
    <div style="position: fixed; 
                bottom: 50px; left: 50px; width: 200px; height: auto; 
                background-color: white; z-index:9999; font-size:14px;
                border:2px solid grey; border-radius:5px; padding: 10px">
    <h4>Legend</h4>
    <p><span style="color:black">●</span> Driver Start</p>
    <p><span style="color:green">▲</span> Pickup Point</p>
    <p><span style="color:red">▼</span> Dropoff Point</p>
    <p><b>Total Distance: {:.2f} km</b></p>
    </div>
    """.format(
        total_distance
    )
    m.get_root().html.add_child(folium.Element(legend_html))

    m.save(output_file)
    logger.info("Map saved to %s", output_file)
    logger.info("Total distance visualized: %.2f km", total_distance)
    return m


def visualize_initial_locations(
    rides,
    drivers,
    output_file="initial_passenger_driver_locations.html",
    center=(35.7258, 51.386),
):
    """
    Quick interactive map of driver and passenger locations before assignment.
    - Drivers: black circles
    - Passenger pickups: green markers
    - Passenger drop-offs: red markers
    """
    m = folium.Map(location=center, zoom_start=12, tiles="OpenStreetMap")

    colors = [
        "#FF0000",
        "#0000FF",
        "#00FF00",
        "#800080",
        "#FFA500",
        "#8B0000",
        "#FF6B6B",
    ]

    # Drivers (distinct colors) with labeled circles
    for idx, (lat, lng) in enumerate(drivers):
        color = colors[idx % len(colors)]
        label = idx + 1
        html = f"""
        <div style="
            background:{color};
            color:white;
            font-weight:bold;
            border:2px solid black;
            border-radius:50%;
            width:32px;
            height:32px;
            text-align:center;
            line-height:32px;
            box-shadow: 1px 1px 4px rgba(0,0,0,0.4);
            ">
            {label}
        </div>
        """
        folium.Marker(
            location=[lat, lng],
            icon=folium.DivIcon(
                html=html,
                icon_size=(32, 32),
                icon_anchor=(16, 16),
            ),
            popup=f"Driver {label}",
            tooltip=f"Driver {label}",
        ).add_to(m)

    # Passengers
    for ridx, ride in enumerate(rides):
        folium.Marker(
            location=[ride["origin_lat"], ride["origin_lng"]],
            popup=f"Ride {ridx + 1} Pickup",
            tooltip=f"Ride {ridx + 1} Pickup",
            icon=folium.Icon(color="green", icon="user", prefix="fa"),
        ).add_to(m)
        folium.Marker(
            location=[ride["dest_lat"], ride["dest_lng"]],
            popup=f"Ride {ridx + 1} Dropoff",
            tooltip=f"Ride {ridx + 1} Dropoff",
            icon=folium.Icon(color="red", icon="flag", prefix="fa"),
        ).add_to(m)
        # Optional dashed line from pickup to dropoff
        folium.PolyLine(
            [
                [ride["origin_lat"], ride["origin_lng"]],
                [ride["dest_lat"], ride["dest_lng"]],
            ],
            color="#888888",
            weight=2,
            opacity=0.6,
            dash_array="5, 8",
        ).add_to(m)

    m.save(output_file)
    logger.info("Initial passenger/driver map saved to %s", output_file)
    return m


def load_data(excel_path: str | Path, sheet: int = 0):
    """Load rides and drivers from the Excel sheet."""
    df = pd.read_excel(excel_path, sheet_name=sheet)
    rides = []
    for _, row in df.iterrows():
        rides.append(
            {
                "origin_lat": row["origin-lat"],
                "origin_lng": row["origin-lng"],
                "dest_lat": row["destination-lat"],
                "dest_lng": row["destination-lng"],
            }
        )

    drivers = []
    for _, row in df.iterrows():
        if pd.notna(row["driver-lat"]) and pd.notna(row["driver-lng"]):
            drivers.append((row["driver-lat"], row["driver-lng"]))

    return rides, drivers


def find_duplicate_passengers(rides):
    """
    Identify potential duplicates: same origin coords requesting rides to different destinations.
    Returns a list of tuples (origin_lat, origin_lng, ride_indices, destinations).
    """
    by_origin = {}
    for idx, r in enumerate(rides):
        key = (r["origin_lat"], r["origin_lng"])
        by_origin.setdefault(key, []).append(idx)

    duplicates = []
    for (olat, olng), ride_indices in by_origin.items():
        if len(ride_indices) > 1:
            destinations = {
                (rides[i]["dest_lat"], rides[i]["dest_lng"]) for i in ride_indices
            }
            if len(destinations) > 1:
                duplicates.append((olat, olng, ride_indices, destinations))
    return duplicates


def run_assignment(
    excel_path: str | Path,
    sheet: int = 0,
    output_map: str = "ride_assignment_map.html",
    initial_map: str = "initial_passenger_driver_locations.html",
    visualize_initial: bool = True,
    visualize: bool = True,
    algorithm: str = "greedy",  # "greedy" or "savings" or "genetic"
):
    """
    Load data, solve assignment, log metrics, and optionally visualize.

    Returns a dict with assignments, distance, vehicles_used, and computation_time.
    """
    excel_path = Path(excel_path)

    start = time.perf_counter()
    rides, drivers = load_data(excel_path, sheet=sheet)

    # Preprocessing: investigate potential duplicate passengers
    duplicates = find_duplicate_passengers(rides)
    if duplicates:
        for olat, olng, ride_indices, destinations in duplicates:
            logger.warning(
                "Potential duplicate passenger at origin (%s, %s); ride indices=%s destinations=%s",
                olat,
                olng,
                ride_indices,
                list(destinations),
            )
    else:
        logger.info(
            "No duplicate passengers (same origin, different destinations) found; proceeding."
        )

    # Optional initial visualization before assignment
    if visualize_initial:
        visualize_initial_locations(rides, drivers, output_file=initial_map)

    savings_progress = None
    if algorithm == "savings":
        assignments, total_distance, savings_progress = solve_ride_assignment_savings(
            rides, drivers
        )
    elif algorithm == "genetic":
        assignments, total_distance = solve_ride_assignment_genetic(rides, drivers)
    else:
        assignments, total_distance = solve_ride_assignment_greedy(rides, drivers)
    computation_time = time.perf_counter() - start
    vehicles_used = sum(1 for a in assignments if len(a) > 0)

    metrics = {
        "total_distance_km": round(total_distance, 2),
        "vehicles_used": vehicles_used,
        "computation_time_s": round(computation_time, 3),
        "assignments": assignments,
        "rides": rides,
        "drivers": drivers,
        "output_map": output_map,
        "savings_progress": savings_progress,
    }

    logger.info("Total distance traveled: %.2f km", metrics["total_distance_km"])
    logger.info("Vehicles used: %s", vehicles_used)
    logger.info("Computation time: %.3f s", computation_time)

    if visualize:
        visualize_solution(rides, drivers, assignments, output_file=output_map)

    # Plot savings progress if applicable
    if savings_progress:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        png_name = f"savings_progress_{ts}.png"
        plt.figure(figsize=(8, 4.5))
        plt.plot(
            list(range(len(savings_progress))),
            savings_progress,
            marker="o",
            color="royalblue",
        )
        plt.title("Total Distance Over Savings Iterations")
        plt.xlabel("Iteration")
        plt.ylabel("Total Distance (km)")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(png_name, dpi=150)
        plt.close()
        logger.info("Saved savings progress plot to %s", png_name)
        metrics["savings_progress_plot"] = png_name

    return metrics
