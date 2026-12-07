"""Store approved pixel regions by screenshot resolution."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


@dataclass(frozen=True)
class Region:
    x: int
    y: int
    w: int
    h: int

    def __post_init__(self):
        if any(type(value) is not int for value in (self.x, self.y, self.w, self.h)):
            raise ValueError('Region coordinates must be integers')
        if self.x < 0 or self.y < 0 or self.w < 1 or self.h < 1:
            raise ValueError('Region must have a positive size and lie inside the screenshot')


def _write(path, data):
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        for attempt in range(3):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.02)
    finally:
        temporary.unlink(missing_ok=True)


class ProfileManager:
    def __init__(self, path):
        self.path = Path(path)
        self.backup = self.path.with_suffix(self.path.suffix + '.bak')

    def load(self):
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text(encoding='utf-8-sig'))
        if not isinstance(data, dict) or data.get('schema') != 1 or not isinstance(data.get('profiles'), dict):
            raise ValueError('Unknown screen calibration profile schema')
        parsed = {}
        for key, regions in data['profiles'].items():
            parts = key.split('x') if isinstance(key, str) else []
            if len(parts) != 2 or not isinstance(regions, dict):
                raise ValueError(f'Invalid screen profile key: {key!r}')
            w, h = int(parts[0]), int(parts[1])
            if w < 1 or h < 1:
                raise ValueError(f'Screen profile dimensions must be positive: {key!r}')
            parsed[(w, h)] = {name: Region(**bounds) for name, bounds in regions.items()}
        return parsed

    def save(self, width, height, regions):
        if width < 1 or height < 1 or any(region.x + region.w > width or region.y + region.h > height
                                          for region in regions.values()):
            raise ValueError('Profile regions must fit the screenshot')
        profiles = self.load()
        profiles[width, height] = dict(regions)
        data = {'schema': 1, 'profiles': {
            f'{w}x{h}': {name: asdict(region) for name, region in bounds.items()}
            for (w, h), bounds in profiles.items()
        }}
        if self.path.exists():
            _write(self.backup, self.path.read_bytes())
        _write(self.path, json.dumps(data, indent=2).encode('utf-8'))

    def restore(self):
        _write(self.path, self.backup.read_bytes())

    @staticmethod
    def resolve(profiles, width, height):
        if width < 1 or height < 1:
            return {}
        if (width, height) in profiles:
            return dict(profiles[width, height])
        target_ratio = width / height
        compatible = [
            (w, h) for w, h in profiles
            if w > 0 and h > 0 and abs((w / h) - target_ratio) / target_ratio <= 0.025
        ]
        if not compatible:
            return {}
        source_width, source_height = min(
            compatible,
            key=lambda size: (abs((size[0] / size[1]) - target_ratio), abs(size[0] - width)),
        )
        scale_x = width / source_width
        scale_y = height / source_height
        resolved = {}
        for name, b in profiles[source_width, source_height].items():
            x = max(0, min(width - 1, round(b.x * scale_x)))
            y = max(0, min(height - 1, round(b.y * scale_y)))
            w = max(1, min(width - x, round(b.w * scale_x)))
            h = max(1, min(height - y, round(b.h * scale_y)))
            resolved[name] = Region(x, y, w, h)
        return resolved
