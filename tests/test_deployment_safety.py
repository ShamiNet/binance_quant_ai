import io
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from deployment.backups import Backups, atomic_copy


class DeploymentSafetyTests(unittest.TestCase):
    @unittest.skipIf(os.name == 'nt', 'POSIX permissions are verified on the Linux staging host.')
    def test_windows_style_source_permissions_are_not_published_world_writable(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, target = Path(temporary) / 'source.py', Path(temporary) / 'target.py'
            source.write_text('safe', encoding='utf-8')
            os.chmod(source, 438)
            atomic_copy(source, target)
            self.assertEqual(target.stat().st_mode & 511, 420)
    def test_rollback_restores_existing_files_and_removes_only_new_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, added = root / 'original.py', root / 'added.py'
            original.write_text('before', encoding='utf-8')
            backups = Backups(root / 'private')
            backups.remember(original)
            backups.remember(added)
            original.write_text('after', encoding='utf-8')
            added.write_text('new', encoding='utf-8')
            backups.restore()
            self.assertEqual(original.read_text(encoding='utf-8'), 'before')
            self.assertFalse(added.exists())

    def test_archive_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / 'unsafe.tar.gz'
            with tarfile.open(archive, 'w:gz') as package:
                item = tarfile.TarInfo('../escape.py')
                item.size = 3
                package.addfile(item, io.BytesIO(b'bad'))
            checker = Path(__file__).resolve().parents[1] / 'deployment/package_check.py'
            result = subprocess.run([sys.executable, '-B', str(checker), str(archive)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
