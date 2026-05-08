"""The dataloader for UBFC-rPPG dataset.

Details for the UBFC-rPPG Dataset see https://sites.google.com/view/ybenezeth/ubfcrppg.
If you use this dataset, please cite this paper:
S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, J. Dubois, "Unsupervised skin tissue segmentation for remote photoplethysmography", Pattern Recognition Letters, 2017.
"""
import glob
import os
import re
from multiprocessing import Pool, Process, Value, Array, Manager

import cv2
import numpy as np
from dataset.data_loader.BaseLoader import BaseLoader
from tqdm import tqdm


class UBFCrPPGLoader(BaseLoader):
    """The data loader for the UBFC-rPPG dataset."""

    def __init__(self, name, data_path, config_data, device=None):
        """Initializes an UBFC-rPPG dataloader.
            Args:
                data_path(str): path of a folder which stores raw video and bvp data.
                e.g. data_path should be "RawData" for below dataset structure:
                -----------------
                     RawData/
                     |   |-- subject1/
                     |       |-- vid.avi
                     |       |-- ground_truth.txt
                     |   |-- subject2/
                     |       |-- vid.avi
                     |       |-- ground_truth.txt
                     |...
                     |   |-- subjectn/
                     |       |-- vid.avi
                     |       |-- ground_truth.txt
                -----------------
                name(string): name of the dataloader.
                config_data(CfgNode): data settings(ref:config.py).
        """
        super().__init__(name, data_path, config_data, device)

    def get_raw_data(self, data_path):
        """Returns data directories under the path(For UBFC-rPPG dataset)."""
        data_dirs = glob.glob(data_path + os.sep + "subject*")
        if not data_dirs:
            raise ValueError(self.dataset_name + " data paths empty!")

        resolved_data_dirs = []
        for data_dir in data_dirs:
            direct_video = os.path.join(data_dir, "vid.avi")
            direct_label = os.path.join(data_dir, "ground_truth.txt")
            if os.path.isfile(direct_video) and os.path.isfile(direct_label):
                resolved_data_dirs.append(data_dir)
                continue

            nested_subject_dirs = glob.glob(os.path.join(data_dir, "subject*"))
            nested_with_files = [
                nested_dir for nested_dir in nested_subject_dirs
                if os.path.isfile(os.path.join(nested_dir, "vid.avi"))
                and os.path.isfile(os.path.join(nested_dir, "ground_truth.txt"))
            ]
            if nested_with_files:
                resolved_data_dirs.append(nested_with_files[0])
                continue

            raise ValueError(
                f"{self.dataset_name} missing vid.avi or ground_truth.txt under: {data_dir}")

        dirs = []
        for data_dir in resolved_data_dirs:
            subject_match = re.search(r'subject(\d+)', data_dir)
            if subject_match is None:
                raise ValueError(
                    f"{self.dataset_name} failed to parse subject index from path: {data_dir}")
            dirs.append({"index": subject_match.group(0), "path": data_dir})
        return dirs

    def split_raw_data(self, data_dirs, begin, end):
        """Returns a subset of data dirs, split with begin and end values."""
        if begin == 0 and end == 1:  # return the full directory if begin == 0 and end == 1
            return data_dirs

        file_num = len(data_dirs)
        choose_range = range(int(begin * file_num), int(end * file_num))
        data_dirs_new = []

        for i in choose_range:
            data_dirs_new.append(data_dirs[i])

        return data_dirs_new

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i, file_list_dict):
        """ invoked by preprocess_dataset for multi_process."""
        filename = os.path.split(data_dirs[i]['path'])[-1]
        saved_filename = data_dirs[i]['index']

        # Read Frames
        if 'None' in config_preprocess.DATA_AUG:
            # Utilize dataset-specific function to read video
            frames = self.read_video(
                os.path.join(data_dirs[i]['path'],"vid.avi"))
        elif 'Motion' in config_preprocess.DATA_AUG:
            # Utilize general function to read video in .npy format
            frames = self.read_npy_video(
                glob.glob(os.path.join(data_dirs[i]['path'],'*.npy')))
        else:
            raise ValueError(f'Unsupported DATA_AUG specified for {self.dataset_name} dataset! Received {config_preprocess.DATA_AUG}.')

        # Read Labels
        if config_preprocess.USE_PSUEDO_PPG_LABEL:
            bvps = self.generate_pos_psuedo_labels(frames, fs=self.config_data.FS)
        else:
            bvps = self.read_wave(
                os.path.join(data_dirs[i]['path'],"ground_truth.txt"))
            
        frames_clips, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
        input_name_list, label_name_list = self.save_multi_process(frames_clips, bvps_clips, saved_filename)
        file_list_dict[i] = input_name_list

    @staticmethod
    def read_video(video_file):
        """Reads a video file, returns frames(T, H, W, 3) """
        VidObj = cv2.VideoCapture(video_file)
        if not VidObj.isOpened():
            raise ValueError(f"Failed to open UBFC-rPPG video file: {video_file}")
        VidObj.set(cv2.CAP_PROP_POS_MSEC, 0)

        expected_frame_count = int(VidObj.get(cv2.CAP_PROP_FRAME_COUNT))
        success, frame = VidObj.read()
        if not success:
            VidObj.release()
            raise ValueError(f"Unable to read first frame from video file: {video_file}")

        frame = cv2.cvtColor(np.array(frame), cv2.COLOR_BGR2RGB)
        if expected_frame_count > 0:
            frame_h, frame_w = frame.shape[:2]
            frames = np.empty((expected_frame_count, frame_h, frame_w, 3), dtype=np.uint8)
            frame_count = 0
            while success:
                frames[frame_count] = np.asarray(frame)
                frame_count += 1
                success, frame = VidObj.read()
                if success:
                    frame = cv2.cvtColor(np.array(frame), cv2.COLOR_BGR2RGB)

            VidObj.release()
            if frame_count == 0:
                raise ValueError(f"No valid frames found in video file: {video_file}")
            if frame_count != expected_frame_count:
                return frames[:frame_count]
            return frames

        frames = [np.asarray(frame)]
        success, frame = VidObj.read()
        while success:
            frame = cv2.cvtColor(np.array(frame), cv2.COLOR_BGR2RGB)
            frame = np.asarray(frame)
            frames.append(frame)
            success, frame = VidObj.read()
        VidObj.release()
        if not frames:
            raise ValueError(f"No valid frames found in video file: {video_file}")
        return np.asarray(frames)

    @staticmethod
    def read_wave(bvp_file):
        """Reads a bvp signal file."""
        with open(bvp_file, "r") as f:
            str1 = f.read()
            str1 = str1.split("\n")
            bvp = [float(x) for x in str1[0].split()]
        return np.asarray(bvp)
