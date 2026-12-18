"""Read a complete rosbag2 recording or an individual storage file."""
import argparse
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def synchronized(streams, main_topic, rate=None, max_skew=None):
    missing = [name for name, rows in streams.items() if not rows]
    if missing:
        raise ValueError(f"Missing or empty topics: {missing}")
    if rate is not None and rate <= 0 or max_skew is not None and max_skew < 0:
        raise ValueError("rate must be positive and max_skew nonnegative")
    stamps = {}
    for name, rows in streams.items():
        rows.sort(key=lambda row: row[0])
        stamps[name] = [row[0] for row in rows]
    result = {key: [] for key in streams}
    result['T'] = []
    previous = None
    dropped = worst = 0
    for index, t in enumerate(stamps[main_topic]):
        if previous is not None and rate and (t - previous) * rate < 1e9:
            continue
        frame = {}
        for name, times in stamps.items():
            i = index if name == main_topic else bisect_left(times, t)
            if i == len(times):
                break  # Do not extrapolate beyond the recording.
            if i and t - times[i - 1] <= times[i] - t and name != main_topic:
                i -= 1
            skew = abs(times[i] - t)
            worst = max(worst, skew)
            if max_skew is not None and skew > max_skew * 1e9:
                break
            frame[name] = (times[i] / 1e9, streams[name][i][1], i)
        else:
            for name, item in frame.items():
                result[name].append(item)
            result['T'].append((t / 1e9, t / 1e9))
            previous = t
            continue
        dropped += 1
    print(f"frames={len(result['T'])} dropped={dropped} max observed skew={worst / 1e9}s")
    if not result['T']:
        raise ValueError("No synchronized frames. Check clock sources and topic coverage.")
    return result


def read_bag(path, topics, main_topic, rate=None, max_skew=None, remap=None):
    reader = rosbag2_py.SequentialReader()
    storage = {'.db3': 'sqlite3', '.mcap': 'mcap'}.get(Path(path).suffix, '') if Path(path).is_file() else ''
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id=storage),
                rosbag2_py.ConverterOptions('', ''))
    types = {topic.name: topic.type for topic in reader.get_all_topics_and_types()}
    streams = {name: [] for name in topics}
    names = {}
    for key in topics:
        actual = (remap or {}).get(key, key)
        if actual not in types and actual.endswith('/controller_state') and key not in (remap or {}):
            actual = actual.removesuffix('controller_state') + 'state'
        if actual not in types or actual in names:
            raise ValueError(f"Missing or ambiguous topic for {key}, available: {types}")
        names[actual] = key
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(names)))
    classes = {name: get_message(types[name]) for name in names}
    fallback = Counter()
    while reader.has_next():
        name, data, record_ns = reader.read_next()
        msg = deserialize_message(data, classes[name])
        stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
        ns = stamp.sec * 10**9 + stamp.nanosec if stamp else 0
        if not ns:
            fallback[name] += 1
            ns = record_ns
        if types[name] == 'geometry_msgs/msg/TwistStamped':
            msg = msg.twist
        streams[names[name]].append((ns, msg))
    print("Using recording time:", dict(fallback))
    return synchronized(streams, main_topic, rate, max_skew)


def recordings(path):
    if path.is_file():
        if path.suffix in ('.db3', '.mcap'):
            yield path
    elif (path / 'metadata.yaml').is_file():
        yield path
    else:
        for child in sorted(path.iterdir()):
            if not child.is_symlink():
                yield from recordings(child)


def run_cli(convert):
    parser = argparse.ArgumentParser()
    parser.add_argument('bag_path', type=Path)
    parser.add_argument('pkl_name', nargs='?', type=Path)
    parser.add_argument('--outdir', type=Path)
    parser.add_argument('--max-skew', type=float, help='Maximum timestamp difference in seconds')
    parser.add_argument('--remap', action='append', default=[], metavar='EXPECTED:=RECORDED')
    args = parser.parse_args()
    bags = list(recordings(args.bag_path))
    if not bags or bool(args.outdir) == bool(args.pkl_name) or len(bags) > 1 and not args.outdir:
        parser.error('Supply a rosbag2 recording and output.pkl, or a collection and --outdir DIR')
    mapping = dict(pair.split(':=', 1) for pair in args.remap)
    outputs = [args.pkl_name or args.outdir / ((p.name if p.is_dir() else p.stem) + '.pkl') for p in bags]
    if len(set(outputs)) != len(outputs):
        parser.error('Duplicate recording names. Convert separately.')
    for bag, dest in zip(bags, outputs):
        if dest.resolve() == bag.resolve():
            parser.error('Output must differ from input')
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(bag, '->', dest)
        convert(bag, dest, max_skew=args.max_skew, remap=mapping)
