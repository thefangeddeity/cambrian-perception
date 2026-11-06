"""Memory accounting from /proc (Linux). RssAnon is the process's own heap and
arrays; file-backed pages (a memory-mapped dataset) are reported apart, since
the kernel can drop those under pressure and they are not real demand."""


def _status():
    out = {}
    try:
        with open('/proc/self/status') as f:
            for line in f:
                k, _, v = line.partition(':')
                if v.strip().endswith('kB'):
                    out[k] = int(v.split()[0]) / 1024.0
    except OSError:
        pass
    return out


def usage_mb():
    s = _status()
    return {'rss_anon': s.get('RssAnon', 0.0), 'rss_file': s.get('RssFile', 0.0),
            'peak_rss': s.get('VmHWM', 0.0)}


def available_mb():
    """MemAvailable: what can be allocated without swapping. Swap is not counted."""
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


class Tracker:
    """Records the largest RssAnon seen at the checkpoints it is told about."""

    def __init__(self):
        self.peak_anon = 0.0
        self.notes = []

    def mark(self, label):
        u = usage_mb()
        self.peak_anon = max(self.peak_anon, u['rss_anon'])
        self.notes.append((label, round(u['rss_anon'], 1)))
        return u['rss_anon']


def require(needed_mb, what, margin_mb=1024.0, limit_mb=None):
    """Fail early and clearly if the allocation would not fit in physical RAM
    (MemAvailable minus a margin for the rest of the machine), or exceeds an
    explicit limit."""
    if limit_mb is not None and needed_mb > limit_mb:
        raise MemoryError(f'{what} needs about {needed_mb:.0f} MB, over the '
                          f'--max-mem limit of {limit_mb:.0f} MB')
    avail = available_mb()
    if avail is not None and needed_mb > avail - margin_mb:
        raise MemoryError(f'{what} needs about {needed_mb:.0f} MB; only '
                          f'{avail:.0f} MB available and {margin_mb:.0f} MB is kept '
                          f'free for the rest of the machine (swap is not counted)')
