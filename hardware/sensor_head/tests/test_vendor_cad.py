"""fetch_vendor_cad.py writes a manufacturer file only when its SHA-256 matches the recorded one."""

import hashlib
import io
import random
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "hardware/sensor_head"))
import fetch_vendor_cad as fv  # noqa: E402

URDF = ROOT / "hardware/urdf_update/out/hexapod_mkii_step_20261122_with_sensor_head.urdf"
BUILT_FROM_VENDOR = (
    "hardware/sensor_head/vendor_cad/orbbec_gemini-336_housing.step",
    "hardware/sensor_head/out/render_meshes/lidar.stl",
    "hardware/sensor_head/out/render_meshes/camera.stl",
    "hardware/sensor_head/out/sensor_head_assembly.step",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def payloads(seed, count=6):
    rng = random.Random(seed)
    return [rng.randbytes(rng.randint(0, 4096)) for _ in range(count)]


def tracked_files():
    """Return Git's paths under hardware/, or None for a source export."""
    if not (ROOT / ".git").exists():
        return None
    return set(
        subprocess.run(
            ["git", "ls-files", "--", "hardware"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
    )


class FetchHashTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def source(self, name, data):
        path = self.tmp / "src" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        return path.as_uri()

    def test_differing_files_are_refused_and_not_written(self):
        for i, data in enumerate(payloads(2)):
            target = self.tmp / f"out/{i}.stp"
            item = fv.Download(self.source(f"{i}", data), digest(data + b"x"), f"out/{i}.stp")
            with self.subTest(size=len(data)):
                with self.assertRaises(ValueError):
                    fv.fetch(item, self.tmp)
                self.assertFalse(target.exists())

    def test_refused_file_leaves_a_stale_target_alone(self):
        target = self.tmp / "out/part.stp"
        target.parent.mkdir()
        target.write_bytes(b"stale")
        item = fv.Download(self.source("a", b"new"), digest(b"other"), "out/part.stp")
        with self.assertRaises(ValueError):
            fv.fetch(item, self.tmp)
        self.assertEqual(target.read_bytes(), b"stale")

    def test_valid_download_writes_new_and_stale_targets(self):
        target = self.tmp / "out/part.stp"
        target.parent.mkdir()
        target.write_bytes(b"stale")
        item = fv.Download(self.source("a", b"new"), digest(b"new"), "out/part.stp")
        fv.fetch(item, self.tmp)
        self.assertEqual(target.read_bytes(), b"new")
        for i, data in enumerate(payloads(1)):
            target = f"out/{i}/part.stp"
            with self.subTest(size=len(data)):
                path = fv.fetch(
                    fv.Download(self.source(f"{i}", data), digest(data), target), self.tmp
                )
                self.assertEqual(path, self.tmp / target)
                self.assertEqual((self.tmp / target).read_bytes(), data)

    def test_zip_members_are_checked_and_extracted(self):
        for seed in range(3):
            members = {
                f"cad/{n}/part_{k}.stp": d
                for k, (n, d) in enumerate(zip("abcd", payloads(seed, 4)))
            }
            archive = self.tmp / f"cad{seed}.zip"
            with zipfile.ZipFile(archive, "w") as z:
                for name, data in members.items():
                    z.writestr(name, data)
            names = list(members)
            for k, name in enumerate(names):
                good = fv.Download(
                    archive.as_uri(), digest(members[name]), f"out/{seed}/{k}.stp", name
                )
                other = names[(k + 1) % len(names)]
                bad = fv.Download(
                    archive.as_uri(), digest(members[name]), f"out/{seed}/{k}x.stp", other
                )
                with self.subTest(seed=seed, member=name):
                    self.assertEqual(fv.fetch(good, self.tmp).read_bytes(), members[name])
                    with self.assertRaises(ValueError):
                        fv.fetch(bad, self.tmp)
                    self.assertFalse((self.tmp / f"out/{seed}/{k}x.stp").exists())

    def assert_directory_hash_matches_an_independent_digest(self):
        rng = random.Random(3)
        for case in range(5):
            tree = self.tmp / f"tree{case}"
            files = {
                f"d{rng.randint(0, 2)}/f{k}.stl": data for k, data in enumerate(payloads(case, 5))
            }
            files[f"d{rng.randint(0, 2)}.stl"] = payloads(case + 10, 1)[0]
            for name, data in files.items():
                (tree / name).parent.mkdir(parents=True, exist_ok=True)
                (tree / name).write_bytes(data)
            lines = "".join(f"{digest(files[n])}  {n}\n" for n in sorted(files))
            with self.subTest(case=case):
                self.assertEqual(fv.directory_sha256(tree), digest(lines.encode()))

    def test_main_fetches_pinned_targets_and_reports_the_hand_made_directory(self):
        self.assert_manifest_names_the_verified_manufacturer_files()
        self.assert_fetched_and_built_paths_are_git_ignored()
        self.assert_no_manufacturer_file_is_tracked()
        self.assert_urdf_references_no_fetched_or_built_vendor_file()
        self.assert_each_mesh_is_in_a_clean_checkout()
        self.assert_directory_hash_matches_an_independent_digest()
        raw_data, zip_data = payloads(4, 2)
        raw_entry, zip_entry = fv.DOWNLOADS
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr(zip_entry.member, zip_data)
        downloads = (
            fv.Download(self.source("lidar.stp", raw_data), digest(raw_data), raw_entry.target),
            fv.Download(
                self.source("camera.zip", archive.getvalue()),
                digest(zip_data),
                zip_entry.target,
                zip_entry.member,
            ),
        )
        (self.tmp / "jetson").mkdir()
        (self.tmp / "jetson/a.stl").write_bytes(b"jetson")
        good = digest(f"{digest(b'jetson')}  a.stl\n".encode())
        for directory, recorded, state, code in (
            ("jetson", good, "ok", 0),
            ("jetson", "0" * 64, "differs", 1),
            ("absent", good, "missing", 0),
        ):
            jetson = fv.ByHand(
                directory, recorded, "Export the robot STEP and run extract_jetson.py."
            )
            out = io.StringIO()
            with (
                self.subTest(state=state),
                patch.object(fv, "ROOT", self.tmp),
                patch.object(fv, "DOWNLOADS", downloads),
                patch.object(fv, "JETSON", jetson),
                redirect_stdout(out),
            ):
                self.assertEqual(fv.main(), code)
                text = out.getvalue()
                self.assertIn(f"{state} {directory}", text)
                self.assertIn(jetson.source, text)
                self.assertIn(recorded, text)
            for entry, d in zip(downloads, (raw_data, zip_data), strict=True):
                fetched = self.tmp / entry.target
                self.assertEqual(fetched.read_bytes(), d)
                fetched.unlink()

    def assert_manifest_names_the_verified_manufacturer_files(self):
        expected = (
            (
                "https://terra-1-g.djicdn.com/65c028cd298f4669a7f0e40e50ba1131/Mid360/mid-360-asm.stp",
                "hardware/sensor_head/vendor_cad/livox_mid-360-asm.stp",
                "b93e9b51282ed319b6aa755e76a132c0eb03306da5f3b9676bcabf2e2ae25f02",
                None,
            ),
            (
                "https://orbbec-debian-repos-aws.s3.amazonaws.com/product/Gemini336_CAD_Files_V2.0.zip",
                "hardware/sensor_head/vendor_cad/orbbec_gemini-336_asm_v2.0.stp",
                "79ee563a2917d94a829e26d27ea72f8ca9a97e1be274763777b8ba3ab02b2051",
                "Gemini336_CAD_Files_V2.0/3D/[3D][STP]Gemini 336 Asm with FOV_V2.0_20241107.stp",
            ),
        )
        self.assertEqual(
            tuple((item.url, item.target, item.sha256, item.member) for item in fv.DOWNLOADS),
            expected,
        )
        self.assertEqual(
            (fv.JETSON.directory, fv.JETSON.sha256),
            (
                "hardware/sensor_head/robot_cad/jetson",
                "ff6695c2bf00ffa602f0637f58979ef0dd7e8ece507ee052cdad1d8e06496ee4",
            ),
        )

    def assert_fetched_and_built_paths_are_git_ignored(self):
        repo = self.tmp / "ignore-repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", "--template="], cwd=repo, check=True)
        (repo / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
        ignored = (
            [d.target for d in fv.DOWNLOADS]
            + [fv.JETSON.directory + "/a.stl"]
            + list(BUILT_FROM_VENDOR)
        )
        for path, expected in [
            *((path, 0) for path in ignored),
            ("hardware/sensor_head/out/sensor_head_plate.step", 1),
        ]:
            with self.subTest(path=path):
                result = subprocess.run(
                    [
                        "git",
                        "-c",
                        "core.excludesFile=/dev/null",
                        "check-ignore",
                        "--no-index",
                        "-q",
                        "--",
                        path,
                    ],
                    cwd=repo,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, expected, result.stderr or path)

    def assert_no_manufacturer_file_is_tracked(self):
        tracked = tracked_files()
        if tracked is None:
            return
        paths = [d.target for d in fv.DOWNLOADS] + list(BUILT_FROM_VENDOR)
        self.assertEqual(
            [t for t in tracked if t in paths or t.startswith(fv.JETSON.directory + "/")], []
        )

    def mesh_paths(self):
        names = {m.get("filename") for m in ET.parse(URDF).getroot().iter("mesh")}
        return sorted((URDF.parent / n).resolve().relative_to(ROOT).as_posix() for n in names)

    def assert_urdf_references_no_fetched_or_built_vendor_file(self):
        vendor = {d.target for d in fv.DOWNLOADS} | set(BUILT_FROM_VENDOR)
        for path in self.mesh_paths():
            with self.subTest(mesh=path):
                self.assertNotIn(path, vendor)
                self.assertFalse(path.startswith(fv.JETSON.directory + "/"))
                self.assertNotIn(Path(path).name, {Path(v).name for v in vendor})

    def assert_each_mesh_is_in_a_clean_checkout(self):
        tracked = tracked_files()
        for path in self.mesh_paths():
            with self.subTest(mesh=path):
                if tracked is not None:
                    self.assertIn(path, tracked, f"{path} is not in the tree")
                self.assertTrue((ROOT / path).is_file(), f"{path} is missing on disk")


if __name__ == "__main__":
    unittest.main()
