import pandas as pd
import numpy as np
import os

from dataloaders.dataloader_base import BASE_DATA

class emg_DATA(BASE_DATA):
    
    def __init__(self, args):
        
        self.used_cols = list(range(10))
        self.col_names = [
            'time', 
            'ch1', 'ch2', 'ch3', 'ch4', 'ch5', 'ch6', 'ch7', 'ch8', 
            'activity_id'
        ]


        self.pos_filter = []
        self.sensor_filter = []
        self.selected_cols = None

        # Filtering channels based on args
        # self.selected_cols = None

        self.label_map = [ 
            (0, 'unmarked'),
            (1, 'hand at rest'),
            (2, 'fist'),
            (3, 'wrist flexion'),
            (4, 'wrist extension'),
            (5, 'radial deviation'),
            (6, 'ulnar deviation'),
            (7, 'extended palm')
        ]

        self.drop_activities = [0]  # drop 'unmarked'

        # Train/val/test keys can be set according to your experiment
        self.train_keys = []
        self.vali_keys = []
        self.test_keys = []

        self.exp_mode = args.exp_mode
        self.split_tag = "sub"

        # LOCV keys grouped properly
        self.LOCV_keys = [[f"{i}_0", f"{i}_1"] for i in range(1, 37)]
        self.all_keys = [f"{i}_{j}" for i in range(1, 37) for j in range(2)]

        self.sub_ids_of_each_sub = {}

        self.file_encoding = {f"{i}": i for i in range(1, 37)}

        self.labelToId = {int(x[0]): i for i, x in enumerate(self.label_map)}
        self.all_labels = list(range(len(self.label_map)))
        self.drop_activities = [self.labelToId[i] for i in self.drop_activities]
        self.no_drop_activities = [item for item in self.all_labels if item not in self.drop_activities]
        self.no_drop_activites = self.no_drop_activities
        super(emg_DATA, self).__init__(args)
        

    def load_all_the_data(self, root_path):
        print(" ----------------------- load all the data -------------------")

        df_dict = {}
        self.sub_ids_of_each_sub = {}

        for subject_num in range(1, 37):
            subject_folder = f"{subject_num:02d}"
            subject_path = os.path.join(root_path, subject_folder)
            if not os.path.exists(subject_path):
                continue

            file_list = os.listdir(subject_path)

            for file in file_list:
                file_path = os.path.join(subject_path, file)
                try:
                    sub_data = pd.read_table(file_path, header=None, sep='\s+', engine='python')
                    # print(f"Read {file_path} shape: {sub_data.shape}")

                    if sub_data.shape[1] != 10:
                        print(f"Warning: unexpected column count {sub_data.shape[1]} in {file_path}")
                        continue

                    sub_data = sub_data.apply(pd.to_numeric, errors='coerce')
                    sub_data.columns = self.col_names
                    sub_data = sub_data.interpolate(method='linear', limit_direction='both')

                    trial = int(file.split('_')[0])  # Extract trial: 1 or 2
                    trial_num = trial - 1  # Make it 0-based: 0 or 1

                    sub = subject_num  # subject number as int
                    sub_id_str = f"{sub}_{trial_num}"

                    # sub_data['sub_id'] = sub_id_str
                    # sub_data['sub'] = sub

                    # if sub not in self.sub_ids_of_each_sub:
                    #     self.sub_ids_of_each_sub[sub] = []
                    # self.sub_ids_of_each_sub[sub].append(sub_id_str)

                    # df_dict[f"{subject_folder}_{file}"] = sub_data
                    sub_data['sub_id'] = sub_id_str
                    sub_data['sub'] = sub_id_str#sub  # keep 'sub' as numeric subject if needed elsewhere

                    self.sub_ids_of_each_sub[sub_id_str] = [sub_id_str]  # key = sub_id_str

                    df_dict[f"{subject_folder}_{file}"] = sub_data
                except Exception as e:
                    print(f"Error reading {file_path}: {e}")

        # Concatenate all data
        df_all = pd.concat(df_dict.values())
        df_all.reset_index(drop=True, inplace=True)

        # Downsampling
        index_list = list(np.arange(0, df_all.shape[0], 3))
        df_all = df_all.iloc[index_list]

        df_all = df_all.set_index('sub_id')

        if "activity_id" in df_all.columns:
            df_all["activity_id"] = df_all["activity_id"].map(self.labelToId)

        # Reorder columns
        if self.selected_cols:
            df_all = df_all[self.selected_cols + ["sub", "activity_id"]]
        else:
            df_all = df_all[self.col_names[1:-1] + ["sub", "activity_id"]]

        data_y = df_all.iloc[:, -1]
        data_x = df_all.iloc[:, :-1]
        data_x = data_x.reset_index()  # Reset index so 'sub_id' becomes a column

        # print(data_x)
        if 'time' in data_x.columns:
            data_x = data_x.drop(columns=['time'])

        return data_x, data_y
