import json
import os
import shutil
from pathlib import Path


class Backups:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=7 << 6)
        os.chmod(self.directory, 7 << 6)
        self.items = []

    def remember(self, target):
        target = Path(target)
        if any(item['target'] == str(target) for item in self.items):
            return
        backup = self.directory / str(len(self.items))
        existed = target.exists()
        if existed:
            shutil.copy2(target, backup)
        self.items.append(dict(target=str(target), backup=str(backup), existed=existed))
        (self.directory / 'index.json').write_text(json.dumps(self.items), encoding='utf-8')

    def restore(self):
        for item in reversed(self.items):
            target = Path(item['target'])
            if item['existed']:
                shutil.copy2(item['backup'], target)
            elif target.exists():
                target.unlink()


def atomic_copy(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.quant-stage')
    shutil.copy2(source, temporary)
    os.chmod(temporary, 420)
    os.replace(temporary, target)
