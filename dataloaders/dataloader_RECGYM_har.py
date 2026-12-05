import pandas as pd
import os

from dataloaders.dataloader_base import BASE_DATA

class RECGYM_HAR_DATA(BASE_DATA):
    """Load RecGym workouts recorded at the wrist, leg, or pocket."""

    def __init__(self, args):
        self.positions = args.pos_select or ["wrist"]
        sensor_columns = {
            "acc": ["A_x", "A_y", "A_z"],
            "gyro": ["G_x", "G_y", "G_z"],
            "cap": ["C_1"],
        }
        sensors = args.sensor_select or list(sensor_columns)
        self.selected_cols = [column for sensor in sensors for column in sensor_columns[sensor]]

        self.label_map = [(0, 'Adductor'),
                          (1, 'ArmCurl'),
                          (2, 'BenchPress'), 
                          (3, 'LegCurl'),
                          (4, 'LegPress'),
                          (5, 'Null'),
                          (6, 'Riding'),
                          (7, 'RopeSkipping'),
                          (8, 'Running'),
                          (9, 'Squat'),
                          (10, 'StairClimber'),
                          (11, 'Walking')]


        self.drop_activities = []
        self.train_keys   = [1,2,3,4,5,6,7,8,9]
        self.vali_keys    = []
        self.test_keys    = [10]

        self.exp_mode     = args.exp_mode

        self.split_tag = "sub"

        self.LOCV_keys = [[1],[2],[3],[4],[5],[6],[7],[8],[9]]
        self.all_keys = [1,2,3,4,5,6,7,8,9,10]
        self.sub_ids_of_each_sub = {}

        self.file_encoding = {} # no use

        self.labelToId = {int(x[0]): i for i, x in enumerate(self.label_map)}
        self.all_labels = list(range(len(self.label_map)))

        self.drop_activities = [self.labelToId[i] for i in self.drop_activities]
        self.no_drop_activites = [item for item in self.all_labels if item not in self.drop_activities]

        super(RECGYM_HAR_DATA, self).__init__(args)


    def load_all_the_data(self, root_path):
        recording_columns = ["Subject", "Position", "Session"]
        columns = recording_columns + self.selected_cols + ["Workout"]
        data = pd.read_csv(os.path.join(root_path, "RecGym.csv"), usecols=columns)
        data = data.loc[data["Position"].isin(self.positions)].dropna().copy()
        if data.empty:
            raise ValueError(f"No RecGym recordings found for positions {self.positions}")

        # Keep windows within a contiguous subject, device position, and session.
        recording = data[recording_columns]
        data["sub_id"] = recording.ne(recording.shift()).any(axis=1).cumsum()
        data = data.rename(columns={"Subject": "sub"})
        data["activity_id"] = data["Workout"].map({name: label for label, name in self.label_map})
        if data["activity_id"].isna().any():
            raise ValueError("RecGym contains an unknown activity label")
        self.sub_ids_of_each_sub = data.groupby("sub")["sub_id"].unique().to_dict()
        data_x = data[["sub_id"] + self.selected_cols + ["sub"]].reset_index(drop=True)
        data_y = data.set_index("sub_id")["activity_id"]
        return data_x, data_y
