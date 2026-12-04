"""
Zarr destriper
"""

import json
import logging
import multiprocessing
import os
from glob import glob
from pathlib import Path, PurePath
from time import time
from typing import Callable, Dict, List, Optional, Tuple, cast

import dask.array as da
import numpy as np
import psutil
import tifffile as tif
import xarray_multiscale
import zarr
from aind_large_scale_prediction._shared.types import ArrayLike, PathLike
from aind_large_scale_prediction.generator.dataset import create_data_loader
from aind_large_scale_prediction.generator.utils import recover_global_position, unpad_global_coords
from aind_large_scale_prediction.io import ImageReaderFactory
from natsort import natsorted
from numcodecs import blosc
from ome_zarr.format import CurrentFormat
from ome_zarr.io import parse_url
from ome_zarr.writer import write_multiscales_metadata

from . import filtering as fl
from .blocked_zarr_writer import BlockedArrayWriter
from .utils import utils

logger = logging.getLogger(__name__)


def read_json_as_dict(filepath: str) -> dict:
    """
    Reads a json as dictionary.
    Parameters
    ------------------------
    filepath: PathLike
        Path where the json is located.
    Returns
    ------------------------
    dict:
        Dictionary with the data the json has.
    """

    dictionary = {}

    if os.path.exists(filepath):
        try:
            with open(filepath) as json_file:
                dictionary = json.load(json_file)

        except UnicodeDecodeError:
            print("Error reading json with utf-8, trying different approach")
            # This might lose data, verify with Jeff the json encoding
            with open(filepath, "rb") as json_file:
                data = json_file.read()
                data_str = data.decode("utf-8", errors="ignore")
                dictionary = json.loads(data_str)

    #             print(f"Reading {filepath} forced: {dictionary}")

    return dictionary


def get_microscope_flats(channel_name: str, derivatives_folder: str) -> Tuple[np.ndarray]:
    """
    Gets the microscope flats

    Parameters
    ----------
    channel_name : str
        Channel to be processed.

    derivatives_folder: str
        Path where the derivatives folder is.

    logger: logging.Logger
        Logging object

    Raises
    ------
    KeyError:
        Raises whenever we can't find the XY folders
        or brain side.

    Returns
    -------
    Tuple[List[ArrayLike], dictionary]
        Tuple with the flafields per brain hemisphere,
        current dark from the microscope and metadata.json
        content.
    """
    flatfield = None
    metadata_json = None

    waves = [p for p in channel_name.split("_") if p.isdigit()]

    metadata_json_path = derivatives_folder.joinpath("metadata.json")

    if metadata_json_path.exists() and len(waves):
        # If the flats exist, I can't apply the flats
        # without the metadata.json since I do not know which
        # brain hemisphere is correct for each flat

        orig_metadata_json = utils.read_json_as_dict(filepath=metadata_json_path)
        curr_emision_wave = int(waves[0])
        tile_config = orig_metadata_json.get("tile_config")
        metadata_json = {}

        if tile_config is None:
            raise ValueError("Please, verify metadata.json")

        # Getting only XY folders for the current emission wave
        # to know which locations used which flatfield
        for time_step, value in tile_config.items():
            config_em_wave = value.get("Laser")

            if int(config_em_wave) == curr_emision_wave:
                x_folder = value.get("X")
                y_folder = value.get("Y")
                brain_side = value.get("Side")  # 0 left hemisphere, 1 right hemisphere

                if x_folder is None or y_folder is None or brain_side is None:
                    raise KeyError("Please, check the data in metadata.json")

                if metadata_json.get(x_folder) is None:
                    metadata_json[x_folder] = {}

                metadata_json[x_folder][y_folder] = int(brain_side)

        # The flats are one per hemisphere, we need to check
        # metadata.json to know which tile is in which laser
        flatfield = [
            tif.imread(g)
            for g in natsorted(glob(f"{derivatives_folder}/FlatReal{curr_emision_wave}_*.tif"))
            if os.path.exists(g)
        ]

        # reading flatfields, we should have 2, one per brain hemisphere
        if len(flatfield) != 2:
            raise ValueError(f"Error while reading the microscope flatfields: {flatfield}")

    return flatfield, metadata_json


def pad_array_n_d(arr: ArrayLike, dim: int = 5) -> ArrayLike:
    """
    Pads a daks array to be in a 5D shape.

    Parameters
    ------------------------

    arr: ArrayLike
        Dask/numpy array that contains image data.
    dim: int
        Number of dimensions that the array will be padded

    Returns
    ------------------------
    ArrayLike:
        Padded dask/numpy array.
    """
    if dim > 5:
        raise ValueError("Padding more than 5 dimensions is not supported.")

    while arr.ndim < dim:
        arr = arr[np.newaxis, ...]
    return arr


def extract_global_to_local(
    global_ids_with_cells: ArrayLike,
    global_slices: Tuple[slice],
    pad: Optional[int] = 0,
) -> ArrayLike:
    """
    Takes global ZYX positions and converts them
    into local ZYX position within the chunk shape.
    It is important to provide the chunk of data with
    overlapping area in each direction to pick cell
    centroids out of the current boundary.

    Parameters
    ----------
    global_ids_with_cells: ArrayLike
        Global ZYX cell centroids with cell ids
        in the last dimension.

    global_slices: Tuple[slice]
        Global coordinate position of this chunk of
        data in the global image.

    pad: Optional[int]
        Padding applied when computing the flows,
        centroids and histograms. Default: 0

    Returns
    -------
    ArrayLike:
        ZYX positions of centroids within the current
        chunk of data.
    """

    start_pos = []
    stop_pos = []

    for c in global_slices:
        start_pos.append(c.start - pad)
        stop_pos.append(c.stop + pad)

    start_pos = np.array(start_pos)
    stop_pos = np.array(stop_pos)

    # Picking locations within current chunk area in global space
    picked_global_ids_with_cells = global_ids_with_cells[
        (global_ids_with_cells[:, 0] >= start_pos[0])
        & (global_ids_with_cells[:, 0] < stop_pos[0])
        & (global_ids_with_cells[:, 1] >= start_pos[1])
        & (global_ids_with_cells[:, 1] < stop_pos[1])
        & (global_ids_with_cells[:, 2] >= start_pos[2])
        & (global_ids_with_cells[:, 2] < stop_pos[2])
    ]

    # Mapping to the local coordinate system of the chunk
    picked_global_ids_with_cells[..., :3] = picked_global_ids_with_cells[..., :3] - start_pos - pad

    # Validating seeds are within block boundaries
    picked_global_ids_with_cells = picked_global_ids_with_cells[
        (picked_global_ids_with_cells[:, 0] >= 0)
        & (picked_global_ids_with_cells[:, 0] <= (stop_pos[0] - start_pos[0]) + pad)
        & (picked_global_ids_with_cells[:, 1] >= 0)
        & (picked_global_ids_with_cells[:, 1] <= (stop_pos[1] - start_pos[1]) + pad)
        & (picked_global_ids_with_cells[:, 2] >= 0)
        & (picked_global_ids_with_cells[:, 2] <= (stop_pos[2] - start_pos[2]) + pad)
    ]

    return picked_global_ids_with_cells


def execute_worker(
    data,
    batch_super_chunk,
    batch_internal_slice,
    cells_config,
    no_cells_config,
    overlap_prediction_chunksize,
    output_destriped_zarr,
    shadow_correction,
    dataset_name,
    logger: logging.Logger,
):

    data = np.squeeze(data, axis=0)

    (
        global_coord_pos,
        global_coord_positions_start,
        global_coord_positions_end,
    ) = recover_global_position(
        super_chunk_slice=batch_super_chunk,  # sample.batch_super_chunk[0],
        internal_slices=batch_internal_slice,  # sample.batch_internal_slice,
    )

    unpadded_global_slice, unpadded_local_slice = unpad_global_coords(
        global_coord_pos=global_coord_pos,
        block_shape=data.shape,
        overlap_prediction_chunksize=overlap_prediction_chunksize,
        dataset_shape=output_destriped_zarr.shape,
    )
    # Converting to 5D
    unpadded_local_slice = list(
        (
            slice(0, 1),
            slice(0, 1),
        )
        + unpadded_local_slice
    )

    # Checking borders
    output_slices = list(
        (
            slice(0, 1),
            slice(0, 1),
        )
        + unpadded_global_slice
    )

    for idx in range(output_destriped_zarr.ndim):
        if output_slices[idx].stop > output_destriped_zarr.shape[idx]:
            rest = output_slices[idx].stop - output_destriped_zarr.shape[idx]
            unpadded_local_slice[idx] = slice(
                unpadded_local_slice[idx].start, unpadded_local_slice[idx].stop - rest
            )
            output_slices[idx] = slice(output_slices[idx].start, output_destriped_zarr.shape[idx])

    output_slices = tuple(output_slices)
    unpadded_local_slice = tuple(unpadded_local_slice)

    filtered_data = np.zeros_like(data)

    input_tile_path = dataset_name.replace(".zarr", "")
    #     print("Input tile path: ", dataset_name, input_tile_path)

    for plane_idx in range(data.shape[-3]):
        filtered_data[plane_idx, ...] = fl.filter_stripes(
            image=data[plane_idx, ...],
            input_tile_path=input_tile_path,
            no_cells_config=no_cells_config,
            cells_config=cells_config,
            shadow_correction=shadow_correction,
            microscope_high_int=2500,
        )

    filtered_data = pad_array_n_d(
        arr=filtered_data[unpadded_local_slice[2:]], dim=output_destriped_zarr.ndim
    )

    filtered_data_converted = np.clip(filtered_data, 0, 65535).astype(np.uint16)

    output_destriped_zarr[output_slices] = filtered_data_converted


#     return filtered_data_converted, output_slices


def _execute_worker(params):
    """
    Worker interface to provide parameters
    """
    return execute_worker(**params)


def helper_schedule_jobs(picked_blocks, pool, logger):

    # Assigning blocks to execution workers
    jobs = [
        pool.apply_async(_execute_worker, args=(picked_block,)) for picked_block in picked_blocks
    ]

    logger.info(f"Dispatcher PID {os.getpid()} dispatching {len(jobs)} jobs")

    # Wait for all processes to finish
    results = [job.get() for job in jobs]  # noqa: F841

    return results


def compute_pyramid(
    data,
    n_lvls,
    scale_axis,
    chunks="auto",
):
    """
    Computes the pyramid levels given an input full resolution image data

    Parameters
    ------------------------

    data: dask.array.core.Array
        Dask array of the image data

    n_lvls: int
        Number of downsampling levels
        that will be applied to the original image

    scale_axis: Tuple[int]
        Scaling applied to each axis

    chunks: Union[str, Sequence[int], Dict[Hashable, int]]
        chunksize that will be applied to the multiscales
        Default: "auto"

    Returns
    ------------------------

    Tuple[List[dask.array.core.Array], Dict]:
        List with the downsampled image(s) and dictionary
        with image metadata
    """

    pyramid = xarray_multiscale.multiscale(
        array=data,
        reduction=xarray_multiscale.reducers.windowed_mean,  # func
        scale_factors=scale_axis,  # scale factors
        preserve_dtype=True,
        chunks=chunks,
    )[:n_lvls]

    return [pyramid_level.data for pyramid_level in pyramid]


def _compute_scales(
    scale_num_levels: int,
    scale_factor: Tuple[float, float, float],
    pixelsizes: Tuple[float, float, float],
    chunks: Tuple[int, int, int, int, int],
    data_shape: Tuple[int, int, int, int, int],
    translation: Optional[List[float]] = None,
) -> Tuple[List, List]:
    """
    Generate the list of coordinate transformations
    and associated chunk options.

    Parameters
    ----------
    scale_num_levels: the number of downsampling levels
    scale_factor: a tuple of scale factors in each spatial dimension (Z, Y, X)
    pixelsizes: a list of pixel sizes in each spatial dimension (Z, Y, X)
    chunks: a 5D tuple of integers with size of each
    chunk dimension (T, C, Z, Y, X)
    data_shape: a 5D tuple of the full resolution image's shape
    translation: a 5 element list specifying the offset
    in physical units in each dimension

    Returns
    -------
    A tuple of the coordinate transforms and chunk options
    """
    transforms = [
        [
            # the voxel size for the first scale level
            {
                "type": "scale",
                "scale": [
                    1.0,
                    1.0,
                    pixelsizes[0],
                    pixelsizes[1],
                    pixelsizes[2],
                ],
            }
        ]
    ]
    if translation is not None:
        transforms[0].append({"type": "translation", "translation": translation})
    chunk_sizes = []
    lastz = data_shape[2]
    lasty = data_shape[3]
    lastx = data_shape[4]
    opts = dict(
        chunks=(
            1,
            1,
            min(lastz, chunks[2]),
            min(lasty, chunks[3]),
            min(lastx, chunks[4]),
        )
    )
    chunk_sizes.append(opts)
    if scale_num_levels > 1:
        for i in range(scale_num_levels - 1):
            last_transform = transforms[-1][0]
            last_scale = cast(List, last_transform["scale"])
            transforms.append(
                [
                    {
                        "type": "scale",
                        "scale": [
                            1.0,
                            1.0,
                            last_scale[2] * scale_factor[0],
                            last_scale[3] * scale_factor[1],
                            last_scale[4] * scale_factor[2],
                        ],
                    }
                ]
            )
            if translation is not None:
                transforms[-1].append({"type": "translation", "translation": translation})
            lastz = int(np.ceil(lastz / scale_factor[0]))
            lasty = int(np.ceil(lasty / scale_factor[1]))
            lastx = int(np.ceil(lastx / scale_factor[2]))
            opts = dict(
                chunks=(
                    1,
                    1,
                    min(lastz, chunks[2]),
                    min(lasty, chunks[3]),
                    min(lastx, chunks[4]),
                )
            )
            chunk_sizes.append(opts)

    return transforms, chunk_sizes


def _get_axes_5d(time_unit: str = "millisecond", space_unit: str = "micrometer") -> List[Dict]:
    """Generate the list of axes.

    Parameters
    ----------
    time_unit: the time unit string, e.g., "millisecond"
    space_unit: the space unit string, e.g., "micrometer"

    Returns
    -------
    A list of dictionaries for each axis
    """
    axes_5d = [
        {"name": "t", "type": "time", "unit": f"{time_unit}"},
        {"name": "c", "type": "channel"},
        {"name": "z", "type": "space", "unit": f"{space_unit}"},
        {"name": "y", "type": "space", "unit": f"{space_unit}"},
        {"name": "x", "type": "space", "unit": f"{space_unit}"},
    ]
    return axes_5d


def _build_ome(
    data_shape: Tuple[int, ...],
    image_name: str,
    channel_names: Optional[List[str]] = None,
    channel_colors: Optional[List[int]] = None,
    channel_minmax: Optional[List[Tuple[float, float]]] = None,
    channel_startend: Optional[List[Tuple[float, float]]] = None,
) -> Dict:
    """
    Create the necessary metadata for an OME tiff image

    Parameters
    ----------
    data_shape: A 5-d tuple, assumed to be TCZYX order
    image_name: The name of the image
    channel_names: The names for each channel
    channel_colors: List of all channel colors
    channel_minmax: List of all (min, max) pairs of channel pixel
    ranges (min value of darkest pixel, max value of brightest)
    channel_startend: List of all pairs for rendering where start is
    a pixel value of darkness and end where a pixel value is
    saturated

    Returns
    -------
    Dict: An "omero" metadata object suitable for writing to ome-zarr
    """
    if channel_names is None:
        channel_names = [f"Channel:{image_name}:{i}" for i in range(data_shape[1])]
    if channel_colors is None:
        channel_colors = [i for i in range(data_shape[1])]
    if channel_minmax is None:
        channel_minmax = [(0.0, 1.0) for _ in range(data_shape[1])]
    if channel_startend is None:
        channel_startend = channel_minmax

    ch = []
    for i in range(data_shape[1]):
        ch.append(
            {
                "active": True,
                "coefficient": 1,
                "color": f"{channel_colors[i]:06x}",
                "family": "linear",
                "inverted": False,
                "label": channel_names[i],
                "window": {
                    "end": float(channel_startend[i][1]),
                    "max": float(channel_minmax[i][1]),
                    "min": float(channel_minmax[i][0]),
                    "start": float(channel_startend[i][0]),
                },
            }
        )

    omero = {
        "id": 1,  # ID in OMERO
        "name": image_name,  # Name as shown in the UI
        "version": "0.4",  # Current version
        "channels": ch,
        "rdefs": {
            "defaultT": 0,  # First timepoint to show the user
            "defaultZ": data_shape[2] // 2,  # First Z section to show the user
            "model": "color",  # "color" or "greyscale"
        },
    }
    return omero


def write_ome_ngff_metadata(
    group: zarr.Group,
    arr: da.Array,
    image_name: str,
    n_lvls: int,
    scale_factors: tuple,
    voxel_size: tuple,
    channel_names: List[str] = None,
    channel_colors: List[str] = None,
    channel_minmax: List[float] = None,
    channel_startend: List[float] = None,
    metadata: dict = None,
):
    """
    Write OME-NGFF metadata to a Zarr group.

    Parameters
    ----------
    group : zarr.Group
        The output Zarr group.
    arr : array-like
        The input array.
    image_name : str
        The name of the image.
    n_lvls : int
        The number of pyramid levels.
    scale_factors : tuple
        The scale factors for downsampling along each dimension.
    voxel_size : tuple
        The voxel size along each dimension.
    channel_names: List[str]
        List of channel names to add to the OMENGFF metadata
    channel_colors: List[str]
        List of channel colors to visualize the data
    chanel_minmax: List[float]
        List of channel min and max values based on the
        image dtype
    channel_startend: List[float]
        List of the channel start and end metadata. This is
        used for visualization. The start and end range might be
        different from the min max and it is usually inside the
        range
    metadata: dict
        Extra metadata to write in the OME-NGFF metadata
    """
    logger.info("Writing OME-Zarr metadata")
    if metadata is None:
        metadata = {}
    fmt = CurrentFormat()

    # Building the OMERO metadata
    ome_json = _build_ome(
        arr.shape,
        image_name,
        channel_names=channel_names,
        channel_colors=channel_colors,
        channel_minmax=channel_minmax,
        channel_startend=channel_startend,
    )
    group.attrs["omero"] = ome_json
    axes_5d = _get_axes_5d()
    output_chunks = (1, 1, 64, 128, 128)
    coordinate_transformations, chunk_opts = _compute_scales(
        n_lvls, scale_factors, voxel_size, output_chunks, arr.shape, None
    )
    fmt.validate_coordinate_transformations(arr.ndim, n_lvls, coordinate_transformations)
    # Setting coordinate transfomations
    datasets = [{"path": str(i)} for i in range(n_lvls)]
    if coordinate_transformations is not None:
        for dataset, transform in zip(datasets, coordinate_transformations):
            dataset["coordinateTransformations"] = transform

    # Writing the multiscale metadata
    write_multiscales_metadata(group, datasets, fmt, axes_5d, **metadata)


def compute_multiscale(
    output_zarr,
    zarr_group,
    scale_factor,
    voxel_size,
    image_name,
    n_levels=3,
):

    start_time = time()
    pyramid_group = output_zarr

    previous_scale = da.from_zarr(pyramid_group, output_zarr.chunks)

    written_pyramid = []

    if np.issubdtype(previous_scale.dtype, np.integer):
        np_info_func = np.iinfo

    else:
        # Floating point
        np_info_func = np.finfo

    # Getting min max metadata for the dtype
    channel_minmax = [
        (
            np_info_func(np.uint16).min,
            np_info_func(np.uint16).max,
        )
        for _ in range(previous_scale.shape[1])
    ]

    # Setting values for SmartSPIM
    # Ideally we would use da.percentile(image_data, (0.1, 95))
    # However, it would take so much time and resources and it is
    # not used that much on neuroglancer
    channel_startend = [(0.0, 350.0) for _ in range(previous_scale.shape[1])]

    # Writing OME-NGFF metadata
    write_ome_ngff_metadata(
        group=zarr_group,
        arr=previous_scale,
        image_name=image_name,
        n_lvls=n_levels,
        scale_factors=scale_factor,
        voxel_size=voxel_size,
        channel_names=[image_name],
        channel_colors=[0x690AFE],
        channel_minmax=channel_minmax,
        channel_startend=channel_startend,
        metadata=None,
    )

    # Writing zarr and performance report
    #     with performance_report(filename=performance_report_path):
    for i in range(1, n_levels):
        if i != 1:
            previous_scale = da.from_zarr(pyramid_group, output_zarr.chunks)

        # Writing zarr
        block_shape = list(
            BlockedArrayWriter.get_block_shape(
                arr=previous_scale,
                target_size_mb=12800,  # 51200,
            )
        )

        # Formatting to 5D block shape
        block_shape = ([1] * (5 - len(block_shape))) + block_shape

        new_scale_factor = ([1] * (len(previous_scale.shape) - len(scale_factor))) + scale_factor

        previous_scale_pyramid = compute_pyramid(
            data=previous_scale,
            scale_axis=new_scale_factor,
            chunks=(1, 1, 64, 128, 128),
            n_lvls=2,
        )
        array_to_write = previous_scale_pyramid[-1]

        # Create the scale dataset
        pyramid_group = zarr_group.create_dataset(
            name=i,
            shape=array_to_write.shape,
            chunks=array_to_write.chunksize,
            dtype=np.uint16,
            compressor=blosc.Blosc(cname="zstd", clevel=3, shuffle=blosc.SHUFFLE),
            dimension_separator="/",
            overwrite=True,
        )

        # Block Zarr Writer
        BlockedArrayWriter.store(array_to_write, pyramid_group, block_shape)
        written_pyramid.append(array_to_write)

    end_time = time()
    logger.info(f"Time to write the dataset: {end_time - start_time}")
    logger.debug(f"Written pyramid: {written_pyramid}")


def producer(
    producer_queue,
    zarr_data_loader,
    logger,
    n_consumers,
):
    """
    Function that sends blocks of data to
    the queue to be acquired by the workers.

    Parameters
    ----------
    producer_queue: multiprocessing.Queue
        Multiprocessing queue where blocks
        are sent to be acquired by workers.

    zarr_data_loader: DataLoader
        Zarr data loader

    logger: logging.Logger
        Logging object

    n_consumers: int
        Number of consumers
    """
    # total_samples = sum(zarr_dataset.internal_slice_sum)
    worker_pid = os.getpid()

    logger.info(f"Starting producer queue: {worker_pid}")
    for i, sample in enumerate(zarr_data_loader):
        producer_queue.put(
            {
                "i": i,
                "data": sample.batch_tensor.numpy(),
                "batch_super_chunk": sample.batch_super_chunk[0],
                "batch_internal_slice": sample.batch_internal_slice,
            },
            block=True,
        )
        logger.debug(f"[+] Worker {worker_pid} setting block {i}")

    for i in range(n_consumers):
        producer_queue.put(None, block=True)

    # zarr_dataset.lazy_data.shape
    logger.debug(f"[+] Worker {worker_pid} -> Producer finished producing data.")


def consumer(
    queue,
    zarr_dataset,
    worker_params,
):
    """
    Function executed in every worker
    to acquire data.

    Parameters
    ----------
    queue: multiprocessing.Queue
        Multiprocessing queue where blocks
        are sent to be acquired by workers.

    zarr_dataset: ArrayLike
        Zarr dataset

    worker_params: dict
        Worker parametes to execute a function.

    results_dict: multiprocessing.Dict
        Results dictionary where outputs
        are stored.
    """
    logger = worker_params["logger"]
    worker_pid = os.getpid()
    logger.debug(f"Starting consumer worker -> {worker_pid}")

    # Setting initial wait so all processes could be created
    # And producer can start generating data
    # sleep(60)

    # Start processing
    total_samples = sum(zarr_dataset.internal_slice_sum)

    while True:
        streamed_dict = queue.get(block=True)

        if streamed_dict is None:
            logger.debug(f"[-] Worker {worker_pid} -> Turn off signal received...")
            break

        logger.debug(
            f"[-] Worker {worker_pid} -> Consuming {streamed_dict['i']} - {streamed_dict['data'].shape} - Super chunk val: {zarr_dataset.curr_super_chunk_pos.value} - internal slice sum: {total_samples}"
        )

        execute_worker(
            data=streamed_dict["data"],
            batch_super_chunk=streamed_dict["batch_super_chunk"],
            batch_internal_slice=streamed_dict["batch_internal_slice"],
            cells_config=worker_params["cells_config"],
            no_cells_config=worker_params["no_cells_config"],
            overlap_prediction_chunksize=worker_params["overlap_prediction_chunksize"],
            output_destriped_zarr=worker_params["output_zarr"],
            shadow_correction=worker_params["shadow_correction"],
            dataset_name=worker_params["dataset_name"],
            logger=logger,
        )

    logger.debug(f"[-] Worker {worker_pid} -> Consumer finished consuming data.")


def resolve_darkfield(derivatives_path: PathLike, darkfield: Optional[np.ndarray] = None):
    """
    Gets the darkfield subtracted before the flatfield is applied.

    A flatfield is valid only with the darkfield it was estimated with,
    so that darkfield is used when it is given. Otherwise the current dark
    from the microscope (derivatives/DarkMaster_cropped.tif) is read.

    Parameters
    ----------
    derivatives_path: PathLike
        Derivatives folder with DarkMaster_cropped.tif.

    darkfield: Optional[np.ndarray]
        Darkfield the flatfield was estimated with. Default: None

    Raises
    ------
    FileNotFoundError:
        If no darkfield is given and DarkMaster_cropped.tif is missing.

    Returns
    -------
    np.ndarray
        The darkfield.
    """
    if darkfield is not None:
        logger.info("Using the darkfield the flatfield was estimated with")
        return darkfield

    darkfield_path = str(Path(derivatives_path).joinpath("DarkMaster_cropped.tif"))
    logger.info(f"Loading darkfield from path: {darkfield_path}")

    try:
        return tif.imread(darkfield_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Please, provide the current dark from the microscope! Provided path: {darkfield_path}"
        )


def destripe_zarr(
    dataset_path: PathLike,
    multiscale: str,
    output_destriped_zarr: PathLike,
    prediction_chunksize: Tuple[int, ...],
    target_size_mb: int,
    n_workers: int,
    batch_size: int,
    super_chunksize: Tuple[int, ...],
    results_folder: PathLike,
    derivatives_path,
    xyz_resolution,
    parameters,
    flatfield=None,
    lazy_callback_fn: Optional[Callable[[ArrayLike], ArrayLike]] = None,
    darkfield=None,
):
    """
    Local 3D combination of predicted gradients.
    This operation is necessary before following
    the flows to the centers identified cells.

    Parameters
    ----------
    dataset_path: str
        Path where the zarr dataset is stored. It could
        be a local path or in a S3 path.

    multiscale: str
        Multiscale to process

    output_destriped_zarr: PathLike
        Path where we want to output the destriped zarr.

    output_cellprob_path: PathLike
        Path where we want to output the cell proabability
        maps. It is not completely necessary to save them
        but it is good for quality control.

    prediction_chunksize: Tuple[int, ...]
        Prediction chunksize.

    target_size_mb: int
        Target size in megabytes the data loader will
        load in memory at a time

    n_workers: int
        Number of workers that will concurrently pull
        data from the shared super chunk in memory

    batch_size: int
        Batch size

    super_chunksize: Optional[Tuple[int, ...]]
        Super chunk size that will be in memory at a
        time from the raw data. If provided, then
        target_size_mb is ignored. Default: None

    results_folder: PathLike
        Path where the results folder for cell segmentation
        is located.

    flatfield: Optional[np.ndarray]
        Estimated flatfield. None applies the flats of the microscope.
        Default: None

    darkfield: Optional[np.ndarray]
        Darkfield the flatfield was estimated with. None subtracts the
        current dark from the microscope (DarkMaster_cropped.tif).
        Default: None

    """

    no_cells_config = parameters["no_cells_config"]
    cells_config = parameters["cells_config"]

    co_cpus = int(utils.get_cpu_limit())

    if n_workers > co_cpus:
        raise ValueError(f"Provided workers {n_workers} > current workers {co_cpus}")

    logger = utils.create_logger(output_log_path=results_folder)
    logger.info(f"{20 * '='} Large-Scale Zarr Destriping {20 * '='}")

    logger.info(f"Processing dataset {dataset_path}")

    # Tracking compute resources
    # Subprocess to track used resources
    manager = multiprocessing.Manager()
    time_points = manager.list()
    cpu_percentages = manager.list()
    memory_usages = manager.list()

    profile_process = multiprocessing.Process(
        target=utils.profile_resources,
        args=(
            time_points,
            cpu_percentages,
            memory_usages,
            20,
        ),
    )
    profile_process.daemon = True
    profile_process.start()

    # Creating zarr data loader
    logger.info("Creating chunked data loader")
    shm_memory = psutil.virtual_memory()
    logger.info(f"Shared memory information: {shm_memory}")

    # The device we will use and pinning memory to speed things up
    device = None

    pin_memory = device is not None
    if device is not None:
        multiprocessing.set_start_method("spawn", force=True)
        logger.debug(
            f"Setting start method to spawn for device {device} and pin_memory {pin_memory}"
        )

    # Getting overlap prediction chunksize
    overlap_prediction_chunksize = (
        0,
        0,
        0,
    )
    logger.info(f"Overlap size based on cell diameter * 2: {overlap_prediction_chunksize}")

    lazy_data = (
        ImageReaderFactory()
        .create(
            data_path=str(dataset_path),
            parse_path=False,
            multiscale=multiscale,
        )
        .as_dask_array()
    )

    original_dataset_shape = lazy_data.shape

    logger.info(f"Lazy data shape: {lazy_data.shape}")

    # Creation of zarr data loader
    zarr_data_loader, zarr_dataset = create_data_loader(
        lazy_data=lazy_data,
        target_size_mb=target_size_mb,
        prediction_chunksize=prediction_chunksize,
        overlap_prediction_chunksize=overlap_prediction_chunksize,
        n_workers=n_workers,
        batch_size=batch_size,
        dtype=np.float32,  # Allowed data type to process with pytorch cuda
        super_chunksize=super_chunksize,
        lazy_callback_fn=lazy_callback_fn,  # partial_lazy_deskewing,
        logger=logger,
        device=device,
        pin_memory=pin_memory,
        override_suggested_cpus=False,
        drop_last=True,
        locked_array=False,
    )

    logger.info(f"Creating destriped zarr in path: {output_destriped_zarr}")

    store = parse_url(path=output_destriped_zarr.parent, mode="w").store
    root_group = zarr.group(store=store)
    dataset_name = Path(output_destriped_zarr).name
    new_channel_group = root_group.create_group(name=dataset_name, overwrite=True)
    output_zarr = new_channel_group.create_dataset(
        name=0,
        shape=original_dataset_shape,
        chunks=(1, 1, 64, 128, 128),
        dtype=np.uint16,
        compressor=blosc.Blosc(cname="zstd", clevel=3, shuffle=blosc.SHUFFLE),
        dimension_separator="/",
        overwrite=True,
    )

    logger.info(f"Created zarr: {output_zarr}")

    # Estimating total batches
    total_batches = np.prod(zarr_dataset.lazy_data.shape) / (
        np.prod(zarr_dataset.prediction_chunksize) * batch_size
    )
    samples_per_iter = n_workers * batch_size
    logger.info(f"Number of batches: {total_batches} - Samples per iteration: {samples_per_iter}")

    logger.info(f"{20 * '='} Starting combination of gradients {20 * '='}")
    start_time = time()

    # Setting exec workers to CO CPUs
    exec_n_workers = co_cpus

    logger.info(f"Number of workers processing data: {exec_n_workers}")

    tile_config = None  # Used when the flats come from the microscope
    retrospective = False if flatfield is None else True

    if os.path.exists(derivatives_path):
        # The darkfield the flatfield was estimated with, or the microscope dark
        darkfield = resolve_darkfield(derivatives_path, darkfield)

        if flatfield is None:
            channel_name = Path(output_destriped_zarr).parent.name
            flatfield, tile_config = get_microscope_flats(
                channel_name=str(channel_name),
                derivatives_folder=derivatives_path,
            )
            # Normalizing and inverting flatfields from the microscope
            flatfield = fl.normalize_image(flatfield)
        #             flatfield = fl.invert_image(flatfield)

        else:
            logger.info("Ignoring microscope flats...")

    shadow_correction = {
        "retrospective": retrospective,
        "flatfield": flatfield,  # Estimated with basicpy or using the flats from the microscope
        "darkfield": darkfield,  # Coming from the microscope
        "tile_config": tile_config,
    }

    #### USING QUEUES test

    # Create consumer processes
    factor = 20

    # Create a multiprocessing queue
    producer_queue = multiprocessing.Queue(maxsize=exec_n_workers * factor)

    worker_params = {
        "cells_config": cells_config,
        "no_cells_config": no_cells_config,
        "overlap_prediction_chunksize": overlap_prediction_chunksize,
        "output_zarr": output_zarr,
        "shadow_correction": shadow_correction,
        "dataset_name": dataset_name,
        "logger": logger,
    }

    logger.info(f"Setting up {exec_n_workers} workers...")
    consumers = [
        multiprocessing.Process(
            target=consumer,
            args=(
                producer_queue,
                zarr_dataset,
                worker_params,
            ),
        )
        for _ in range(exec_n_workers)
    ]

    # Start consumer processes
    for consumer_process in consumers:
        consumer_process.start()

    # Main process acts as the producer
    producer(producer_queue, zarr_data_loader, logger, exec_n_workers)

    # Wait for consumer processes to finish
    for consumer_process in consumers:
        consumer_process.join()

    end_time = time()

    scale_factor = [2, 2, 2]

    multiscale_time_start = time()

    compute_multiscale(
        output_zarr=output_zarr,
        zarr_group=new_channel_group,
        scale_factor=scale_factor,
        voxel_size=[
            xyz_resolution[-1],
            xyz_resolution[-2],
            xyz_resolution[-3],
        ],
        image_name=dataset_name,
        n_levels=3,
    )
    multiscale_time_end = time()

    logger.info(f"Processing destripe flatfield time: {end_time - start_time} seconds")
    logger.info(
        f"Processing multiscale time: {multiscale_time_end - multiscale_time_start} seconds"
    )

    # Getting tracked resources and plotting image
    utils.stop_child_process(profile_process)

    if len(time_points):
        utils.generate_resources_graphs(
            time_points,
            cpu_percentages,
            memory_usages,
            results_folder,
            "zarr_destriper",
        )


def get_flat_for_side(estimated_channel_flats, channel_name, side, kind="flatfield"):
    """
    Gets the estimated flatfield of a laser side by matching the side in the
    file name (estimated_flat_laser_<channel>_side_<side>.tif), not by its
    position in the list, since a side without tiles has no flatfield.
    The darkfields (estimated_dark_laser_<channel>_side_<side>.tif) are
    matched the same way with kind="darkfield".

    Parameters
    ----------
    estimated_channel_flats: List[PathLike]
        Estimated flatfield paths of the channel.
    channel_name: str
        Channel name, used for the error message.
    side: str
        Laser side as it appears in laser_tiles.json.
    kind: str
        "flatfield" or "darkfield", used for the error message.
        Default: "flatfield"

    Returns
    -------
    PathLike
        Path of the flatfield of that side.

    Raises
    ------
    FileNotFoundError
        If there is not exactly one file for that side.
    """
    suffix = f"_side_{side}.tif"
    matches = [flat for flat in estimated_channel_flats if PurePath(flat).name.endswith(suffix)]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one {kind} ending in '{suffix}' for channel {channel_name}, "
            f"found {len(matches)}: {[str(flat) for flat in estimated_channel_flats]}"
        )

    return matches[0]


def destripe_channel(
    zarr_dataset_path,
    derivatives_path,
    channel_name,
    results_folder,
    xyz_resolution,
    estimated_channel_flats,
    laser_tiles,
    parameters,
    estimated_channel_darks=None,
):
    """
    Destripes and flatfield-corrects every tile of a channel.

    Each tile gets the flatfield of its laser side and, when given, the
    darkfield that flatfield was estimated with
    (estimated_dark_laser_<channel>_side_<side>.tif). Without darkfields
    the current dark from the microscope is subtracted.

    Parameters
    ----------
    estimated_channel_flats: List[PathLike]
        Naturally sorted flatfields of the channel, one per laser side.

    laser_tiles: Dict[str, List[str]]
        Tile names of each laser side.

    estimated_channel_darks: Optional[List[PathLike]]
        Naturally sorted darkfields of the channel, one per laser side.
        Default: None
    """
    channel_dataset = f"{zarr_dataset_path}/{channel_name}"

    destriped_data_folder = results_folder.joinpath("destriped_data")

    utils.create_folder(destriped_data_folder)

    tile_paths = []
    if utils.is_s3_path(str(channel_dataset)):
        bucket_name, prefix = utils.split_s3_path(str(channel_dataset))
        tile_paths = utils.list_s3_folders(bucket=bucket_name, prefix=prefix, extension=".ome.zarr")

        tile_paths = [f"{channel_dataset}/{tile_path}" for tile_path in tile_paths]

    else:
        channel_dataset = Path(channel_dataset)
        tile_paths = list(channel_dataset.glob("*.zarr"))

    for tile_path in tile_paths:
        tile_path_parsed = PurePath(tile_path)
        output_folder = destriped_data_folder.joinpath(f"{channel_name}/{tile_path_parsed.name}")
        print(
            f"Processing {tile_path} - writing to: {output_folder} - derivatives: {derivatives_path}"
        )

        flatfield_path = None
        darkfield_path = None
        tile_path_stem = tile_path_parsed.stem.rsplit(".", 1)[0]
        for side, tiles in laser_tiles.items():
            if tile_path_stem in tiles:
                flatfield_path = get_flat_for_side(estimated_channel_flats, channel_name, side)
                if estimated_channel_darks:
                    darkfield_path = get_flat_for_side(
                        estimated_channel_darks, channel_name, side, kind="darkfield"
                    )
                break

        if flatfield_path is None:
            raise ValueError(f"Tile {tile_path} not found in {laser_tiles}")

        flatfield = tif.imread(str(flatfield_path))
        print(f"Reading flatfield from {flatfield_path} - shape: {flatfield.shape}")

        darkfield = None
        if darkfield_path is not None:
            darkfield = tif.imread(str(darkfield_path))
            print(f"Reading darkfield from {darkfield_path} - shape: {darkfield.shape}")

        destripe_zarr(
            dataset_path=tile_path,
            multiscale="0",
            output_destriped_zarr=output_folder,
            prediction_chunksize=(64, 1600, 2000),
            target_size_mb=3072,
            n_workers=0,
            batch_size=1,
            super_chunksize=(384, 1600, 2000),
            results_folder=results_folder,
            derivatives_path=derivatives_path,
            xyz_resolution=xyz_resolution,
            parameters=parameters,
            flatfield=flatfield,
            lazy_callback_fn=None,
            darkfield=darkfield,
        )


def validate_capsule_inputs(input_elements: List[str]) -> List[str]:
    """
    Validates input elemts for a capsule in
    Code Ocean.

    Parameters
    -----------
    input_elements: List[str]
        Input elements for the capsule. This
        could be sets of files or folders.

    Returns
    -----------
    List[str]
        List of missing files
    """

    missing_inputs = []
    for required_input_element in input_elements:
        required_input_element = Path(required_input_element)

        if not required_input_element.exists():
            missing_inputs.append(str(required_input_element))

    return missing_inputs
