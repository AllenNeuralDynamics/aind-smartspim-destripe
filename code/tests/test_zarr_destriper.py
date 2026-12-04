"""
Test readers
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile as tif

sys.path.append("../")

from unittest.mock import MagicMock, mock_open, patch

from aind_smartspim_destripe import zarr_destriper
from aind_smartspim_destripe.zarr_destriper import (
    destripe_channel,
    extract_global_to_local,
    get_flat_for_side,
    get_microscope_flats,
    pad_array_n_d,
    read_json_as_dict,
    resolve_darkfield,
)


class TestZarrDestriper(unittest.TestCase):
    @patch("builtins.open", new_callable=mock_open, read_data='{"key": "value"}')
    @patch("os.path.exists", return_value=True)
    def test_read_json_as_dict_valid(self, mock_exists, mock_open):
        """
        Test read a valid citionari
        """
        result = read_json_as_dict("fake_path.json")
        self.assertEqual(result, {"key": "value"})

    @patch("builtins.open", side_effect=UnicodeDecodeError("utf-8", b"", 0, 1, "error"))
    @patch("os.path.exists", return_value=True)
    def test_read_json_as_dict_unicode_error(self, mock_exists, mock_open):
        """
        Test read json when unicode error
        """
        with self.assertRaises(UnicodeDecodeError):
            read_json_as_dict("fake_path.json")

    @patch("os.path.exists", return_value=False)
    def test_read_json_as_dict_file_not_found(self, mock_exists):
        """
        Reads json when it does not exist
        """
        result = read_json_as_dict("fake_path.json")
        self.assertEqual(result, {})

    def test_pad_array_n_d(self):
        arr = np.zeros((3, 3))
        padded = pad_array_n_d(arr, dim=5)
        self.assertEqual(padded.shape, (1, 1, 1, 3, 3))

    def test_extract_global_to_local(self):
        """
        Test extract global ids to local
        """
        global_ids = np.array([[10, 20, 30, 1], [40, 50, 60, 2]])
        global_slices = (slice(5, 15), slice(15, 25), slice(25, 35))
        local_ids = extract_global_to_local(global_ids, global_slices)
        self.assertTrue(np.all(local_ids[:, :3] >= 0))

    def test_extract_global_to_local_with_pad(self):
        """extract_global_to_local maps coordinates correctly when pad > 0."""
        global_ids = np.array([[10, 20, 30, 1]])
        global_slices = (slice(5, 15), slice(15, 25), slice(25, 35))
        local_ids = extract_global_to_local(global_ids, global_slices, pad=2)
        # start_pos = [3, 13, 23], local = [10-3-2, 20-13-2, 30-23-2] = [5, 5, 5]
        self.assertEqual(len(local_ids), 1)
        np.testing.assert_array_equal(local_ids[0, :3], [5, 5, 5])

    def test_pad_array_n_d_already_5d(self):
        """pad_array_n_d leaves a 5D array unchanged."""
        arr = np.zeros((1, 1, 2, 3, 4))
        padded = pad_array_n_d(arr, dim=5)
        self.assertEqual(padded.shape, (1, 1, 2, 3, 4))

    def test_pad_array_n_d_dim_exceeds_max(self):
        """pad_array_n_d raises ValueError when dim > 5."""
        arr = np.zeros((3, 3))
        with self.assertRaises(ValueError):
            pad_array_n_d(arr, dim=6)

    def test_get_microscope_flats_no_metadata(self):
        """get_microscope_flats returns (None, None) when metadata.json is absent."""
        derivatives_folder = MagicMock()
        derivatives_folder.joinpath.return_value.exists.return_value = False

        flatfield, metadata = get_microscope_flats("Ex_488_Em_525", derivatives_folder)
        self.assertIsNone(flatfield)
        self.assertIsNone(metadata)

    @patch("aind_smartspim_destripe.zarr_destriper.os.path.exists", return_value=True)
    @patch("aind_smartspim_destripe.zarr_destriper.tif")
    @patch("aind_smartspim_destripe.zarr_destriper.glob")
    @patch("aind_smartspim_destripe.zarr_destriper.utils.read_json_as_dict")
    def test_get_microscope_flats_valid(self, mock_read_json, mock_glob, mock_tif, mock_os_exists):
        """get_microscope_flats parses tile_config and loads two hemisphere flatfields."""
        mock_read_json.return_value = {
            "tile_config": {
                "0": {"Laser": "488", "X": "X_0001", "Y": "X_0001_Y_0001", "Side": 0},
                "1": {"Laser": "488", "X": "X_0002", "Y": "X_0002_Y_0001", "Side": 1},
            }
        }
        mock_glob.return_value = [
            "/flat/FlatReal488_left.tif",
            "/flat/FlatReal488_right.tif",
        ]
        mock_tif.imread.return_value = np.ones((50, 50), dtype=np.uint16)

        derivatives_folder = MagicMock()
        derivatives_folder.joinpath.return_value.exists.return_value = True

        flatfields, metadata = get_microscope_flats("Ex_488_Em_525", derivatives_folder)

        self.assertEqual(len(flatfields), 2)
        self.assertIn("X_0001", metadata)
        self.assertIn("X_0002", metadata)
        mock_os_exists.assert_called()


class TestResolveDarkfield(unittest.TestCase):
    """Tests for the darkfield subtracted before the flatfield"""

    def test_the_estimated_darkfield_is_used_when_given(self):
        """Tests that the microscope dark is not read when a darkfield is given"""
        darkfield = np.full((4, 5), 101, dtype=np.uint16)

        with patch.object(zarr_destriper.tif, "imread") as imread:
            result = resolve_darkfield(Path("/derivatives"), darkfield)

        self.assertIs(result, darkfield)
        imread.assert_not_called()

    def test_the_microscope_dark_without_a_darkfield(self):
        """Tests the fallback to DarkMaster_cropped.tif"""
        with tempfile.TemporaryDirectory() as folder:
            tif.imwrite(Path(folder) / "DarkMaster_cropped.tif", np.full((4, 5), 105, np.uint16))

            result = resolve_darkfield(Path(folder))

        np.testing.assert_array_equal(result, np.full((4, 5), 105))

    def test_missing_microscope_dark(self):
        """Tests the error when no darkfield is available"""
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                resolve_darkfield(Path(folder))


class TestDestripeChannel(unittest.TestCase):
    """Tests for the flatfield and darkfield given to each tile"""

    def setUp(self):
        """Builds a local channel with one tile per laser side"""
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.channel = "Ex_488_Em_525"
        for tile in ("431150_479930", "495950_479930"):
            (self.root / "data" / self.channel / f"{tile}.ome.zarr").mkdir(parents=True)
        self.laser_tiles = {"0": ["431150_479930"], "1": ["495950_479930"]}

    def tearDown(self):
        self.folder.cleanup()

    def write(self, kind, side, value):
        """Writes one flatfield or darkfield of the channel"""
        path = self.root / f"estimated_{kind}_laser_{self.channel}_side_{side}.tif"
        tif.imwrite(path, np.full((4, 5), value, dtype=np.float32))
        return path

    def run_channel(self, flats, darks=None):
        """Runs destripe_channel with the destriping replaced by a recorder"""
        with patch.object(zarr_destriper, "destripe_zarr") as destripe:
            destripe_channel(
                zarr_dataset_path=str(self.root / "data"),
                derivatives_path=self.root / "derivatives",
                channel_name=self.channel,
                results_folder=self.root / "results",
                xyz_resolution=[2.0, 1.8, 1.8],
                estimated_channel_flats=flats,
                laser_tiles=self.laser_tiles,
                parameters={},
                estimated_channel_darks=darks,
            )
        return {
            Path(str(call.kwargs["dataset_path"])).name: call.kwargs
            for call in destripe.call_args_list
        }

    def test_each_tile_gets_the_flat_and_dark_of_its_side(self):
        """Tests the per-side selection of both corrections"""
        flats = [self.write("flat", 0, 0.5), self.write("flat", 1, 0.8)]
        darks = [self.write("dark", 0, 101), self.write("dark", 1, 109)]

        calls = self.run_channel(flats, darks)

        side_0, side_1 = calls["431150_479930.ome.zarr"], calls["495950_479930.ome.zarr"]
        self.assertAlmostEqual(float(side_0["flatfield"][0, 0]), 0.5, places=6)
        self.assertEqual(float(side_0["darkfield"][0, 0]), 101)
        self.assertAlmostEqual(float(side_1["flatfield"][0, 0]), 0.8, places=6)
        self.assertEqual(float(side_1["darkfield"][0, 0]), 109)

    def test_without_darks_the_microscope_dark_is_used(self):
        """Tests that no darkfield is passed when the channel has none"""
        flats = [self.write("flat", 0, 0.5), self.write("flat", 1, 0.8)]

        calls = self.run_channel(flats)

        self.assertTrue(all(call["darkfield"] is None for call in calls.values()))

    def test_a_missing_side_file_is_an_error(self):
        """Tests the errors for a side without a flatfield or a darkfield"""
        flats = [self.write("flat", 1, 0.8)]
        with self.assertRaises(FileNotFoundError):
            self.run_channel(flats)

        flats = [self.write("flat", 0, 0.5), self.write("flat", 1, 0.8)]
        with self.assertRaises(FileNotFoundError):
            self.run_channel(flats, [self.write("dark", 0, 101)])

    def test_an_unknown_tile_is_an_error(self):
        """Tests the error for a tile in no laser side"""
        self.laser_tiles = {"0": ["431150_479930"]}
        flats = [self.write("flat", 0, 0.5)]

        with self.assertRaises(ValueError):
            self.run_channel(flats)


class TestGetFlatForSide(unittest.TestCase):
    """Tests the side-to-flatfield matching"""

    CH = "Ex_488_Em_525"

    def flats(self, *sides):
        return [f"/data/estimated_flat_laser_{self.CH}_side_{s}.tif" for s in sides]

    def test_matches_by_side_name(self):
        flats = self.flats(0, 1)
        self.assertTrue(get_flat_for_side(flats, self.CH, "1").endswith("_side_1.tif"))
        self.assertTrue(get_flat_for_side(flats, self.CH, "0").endswith("_side_0.tif"))

    def test_only_side_one_exists(self):
        """A position index would raise IndexError here"""
        flats = self.flats(1)
        self.assertTrue(get_flat_for_side(flats, self.CH, "1").endswith("_side_1.tif"))

    def test_missing_side_raises(self):
        with self.assertRaises(FileNotFoundError):
            get_flat_for_side(self.flats(1), self.CH, "0")

    def test_darkfields_are_matched_the_same_way(self):
        """Tests the per-side darkfields written next to the flatfields"""
        darks = [f"/data/estimated_dark_laser_{self.CH}_side_{s}.tif" for s in (0, 1)]
        self.assertTrue(
            get_flat_for_side(darks, self.CH, "1", kind="darkfield").endswith("_side_1.tif")
        )
        with self.assertRaisesRegex(FileNotFoundError, "one darkfield"):
            get_flat_for_side(darks[:1], self.CH, "1", kind="darkfield")
