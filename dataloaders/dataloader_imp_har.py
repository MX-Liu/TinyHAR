# import pandas as pd
# import numpy as np
# import os

# from dataloaders.dataloader_base import BASE_DATA

# class imp_DATA(BASE_DATA):
    
#     def __init__(self, args):
        
#         self.used_cols = list(range(10))
#         self.col_names = [
#             "magnitude","phase","ax","ay","az","gx","gy","gz","activity_id"
#         ]


#         self.pos_filter = []
#         self.sensor_filter = []
#         self.selected_cols = None

#         # Filtering channels based on args
#         # self.selected_cols = None

#         self.label_map = [ 
#             (0, 'unmarked'),
#             (1, 'Box'),
#             (2, 'Biceps Curl '),
#             (3, 'Chest Press'),
#             (4, 'Shoulder+ChestPress'),
#             (5, 'Arm hold+Shoulder Press'),
#             (6, 'Arm Opener'),
#         ]

#         self.drop_activities = [0]  # drop 'unmarked'

#         # Train/val/test keys can be set according to your experiment
#         self.train_keys = []
#         self.vali_keys = []
#         self.test_keys = []

#         self.exp_mode = args.exp_mode
#         self.split_tag = "sub"

#         # LOCV keys grouped properly
#         # self.LOCV_keys = [[f"{i}_0", f"{i}_1"] for i in range(1, 37)]
#         # self.all_keys = [f"{i}_{j}" for i in range(1, 37) for j in range(2)]
#         self.LOCV_keys = [[f"{i}_0", f"{i}_1"] for i in range(0, 10)]
#         self.all_keys = [f"{i}_{j}" for i in range(0, 10) for j in range(2)]


#         self.sub_ids_of_each_sub = {}

#         self.file_encoding = {f"{i}": i for i in range(0, 10)}

#         self.labelToId = {int(x[0]): i for i, x in enumerate(self.label_map)}

#         self.all_labels = list(range(len(self.label_map)))
#         self.drop_activities = [self.labelToId[i] for i in self.drop_activities]
#         self.no_drop_activities = [item for item in self.all_labels if item not in self.drop_activities]
#         self.no_drop_activites = self.no_drop_activities
#         super(imp_DATA, self).__init__(args)
        

#     def load_all_the_data(self, root_path):
#         print(" ----------------------- load all the data -------------------")

#         df_dict = {}
#         self.sub_ids_of_each_sub = {}

#         for subject_num in range(0, 10):
#             # for day_num in range(0, 5):

#             subject_folder = f"P{subject_num}/day0/" # only use day0 for simplicity
            
#             subject_path = os.path.join(root_path, subject_folder)

#             if not os.path.exists(subject_path):
#                 print(f"Warning: subject path {subject_path} does not exist.")
#                 continue

#             for trial_num in range(0,2):
#                 sub_data = self.load_data(subject_path,modality="mpraw", mergeKind = "arm", session=0)
#                 if sub_data.shape[1] != 9:
#                     print(f"Warning: unexpected column count {sub_data.shape[1]} in {subject_path}")
#                     continue
                
#                 sub_data = sub_data.apply(pd.to_numeric, errors='coerce')
#                 sub_data.columns = self.col_names
#                 sub_data = sub_data.interpolate(method='linear', limit_direction='both')
#                 print(f"Loaded data for subject {subject_num}, trial {trial_num}: shape {sub_data.shape}")
#                 sub = subject_num  # subject number as int

#                 sub_id_str = f"{sub}_{trial_num}"
#                 sub_data['sub_id'] = sub_id_str
#                 sub_data['sub'] = sub_id_str#sub  # keep 'sub' as numeric subject if needed elsewhere

#                 self.sub_ids_of_each_sub[sub_id_str] = [sub_id_str]  # key = sub_id_str

#                 df_dict[sub_id_str] = sub_data

#         # Concatenate all data
#         df_all = pd.concat(df_dict.values())
#         df_all.reset_index(drop=True, inplace=True)

#         # Downsampling
#         index_list = list(np.arange(0, df_all.shape[0], 3))
#         df_all = df_all.iloc[index_list]

#         df_all = df_all.set_index('sub_id')

#         if "activity_id" in df_all.columns:
#             df_all["activity_id"] = df_all["activity_id"].map(self.labelToId)

#         # Reorder columns
#         if self.selected_cols:
#             df_all = df_all[self.selected_cols + ["sub", "activity_id"]]
#         else:
#             df_all = df_all[self.col_names[:-1] + ["sub", "activity_id"]]



#         data_y = df_all.iloc[:, -1]
#         data_x = df_all.iloc[:, :-1]
#         data_x = data_x.reset_index()  # Reset index so 'sub_id' becomes a column

#         # print(data_x)
#         if 'time' in data_x.columns:
#             data_x = data_x.drop(columns=['time'])
#         return data_x, data_y


#     def load_data(self, folder,modality="mpraw", mergeKind = "arm", session=0):
        
#         if mergeKind == "arm":
#             data_path = folder + "/eis_imu_raw_data_arm_"+str(session)+".csv"
#         elif mergeKind == "leg":
#             data_path = folder + "/eis_imu_raw_data_leg_"+str(session)+"_mo.csv"
#         else:
#             assert False, "please select the dataset type!"
            
#         # print(data_path)
#         # print(modality)
#         dataDF = pd.read_csv(data_path)
        
#         #standardlization
#         dataDF['magnitude'] = (dataDF['magnitude'] - dataDF['magnitude'].mean()) / dataDF['magnitude'].std()
#         dataDF['phase'] = (dataDF['phase'] - dataDF['phase'].mean()) / dataDF['phase'].std()  
        
#         dataDF["acc"] = np.sqrt(dataDF['ax']*dataDF['ax'] + dataDF['ay']*dataDF['ay'] + dataDF['az']*dataDF['az'])
#         dataDF["gyr"] = np.sqrt(dataDF['gx']*dataDF['gx'] + dataDF['gy']*dataDF['gy'] + dataDF['gz']*dataDF['gz'])
        
#         dataDF['acc'] = (dataDF['acc'] - dataDF['acc'].mean()) / dataDF['acc'].std()
#         dataDF['gyr'] = (dataDF['gyr'] - dataDF['gyr'].mean()) / dataDF['gyr'].std()  


#         if modality == "mp":
#             dataDFnew = dataDF[["magnitude","phase","acc","gyr","label"]]
            
#         elif modality == "ag":
#             dataDFnew = dataDF[["acc","gyr","magnitude","phase","label"]]
#             # print("get data from ag")
            
#         elif modality == "mpraw":
#             dataDF['ax'] = (dataDF['ax'] - dataDF['ax'].mean()) / dataDF['ax'].std()
#             dataDF['ay'] = (dataDF['ay'] - dataDF['ay'].mean()) / dataDF['ay'].std()
#             dataDF['az'] = (dataDF['az'] - dataDF['az'].mean()) / dataDF['az'].std()

#             dataDF['gx'] = (dataDF['gx'] - dataDF['gx'].mean()) / dataDF['gx'].std()
#             dataDF['gy'] = (dataDF['gy'] - dataDF['gy'].mean()) / dataDF['gy'].std()
#             dataDF['gz'] = (dataDF['gz'] - dataDF['gz'].mean()) / dataDF['gz'].std()
#             dataDFnew = dataDF[["magnitude","phase","ax","ay","az","gx","gy","gz","label"]]
            
#         elif  modality == "agraw":
#             dataDF['ax'] = (dataDF['ax'] - dataDF['ax'].mean()) / dataDF['ax'].std()
#             dataDF['ay'] = (dataDF['ay'] - dataDF['ay'].mean()) / dataDF['ay'].std()
#             dataDF['az'] = (dataDF['az'] - dataDF['az'].mean()) / dataDF['az'].std()

#             dataDF['gx'] = (dataDF['gx'] - dataDF['gx'].mean()) / dataDF['gx'].std()
#             dataDF['gy'] = (dataDF['gy'] - dataDF['gy'].mean()) / dataDF['gy'].std()
#             dataDF['gz'] = (dataDF['gz'] - dataDF['gz'].mean()) / dataDF['gz'].std()
#             dataDFnew = dataDF[["ax","ay","az","gx","gy","gz","magnitude","phase","label"]]
#         else:
#             dataDFnew = dataDF[["magnitude","phase","acc","gyr","label"]]
#             assert False,"Please select right modality!"

#         data = dataDFnew.iloc[:,0:-1]
#         labels = dataDFnew.iloc[:,-1]
        
#         # data = data.diff()
#         # print(labels.unique())
        
#         # return data, labels
#         return dataDFnew

import pandas as pd
import numpy as np
import os

from dataloaders.dataloader_base import BASE_DATA

def load_data(folder,modality="mpraw", mergeKind = "arm", session=0):
    
    if mergeKind == "arm":
        data_path = folder + "/eis_imu_raw_data_arm_"+str(session)+".csv"
    elif mergeKind == "leg":
        data_path = folder + "/eis_imu_raw_data_leg_"+str(session)+"_mo.csv"
    else:
        assert False, "please select the dataset type!"
        

    dataDF = pd.read_csv(data_path)
    
    #standardlization
    dataDF['magnitude'] = (dataDF['magnitude'] - dataDF['magnitude'].mean()) / dataDF['magnitude'].std()
    dataDF['phase'] = (dataDF['phase'] - dataDF['phase'].mean()) / dataDF['phase'].std()  
    
    dataDF["acc"] = np.sqrt(dataDF['ax']*dataDF['ax'] + dataDF['ay']*dataDF['ay'] + dataDF['az']*dataDF['az'])
    dataDF["gyr"] = np.sqrt(dataDF['gx']*dataDF['gx'] + dataDF['gy']*dataDF['gy'] + dataDF['gz']*dataDF['gz'])
    
    dataDF['acc'] = (dataDF['acc'] - dataDF['acc'].mean()) / dataDF['acc'].std()
    dataDF['gyr'] = (dataDF['gyr'] - dataDF['gyr'].mean()) / dataDF['gyr'].std()  


    if modality == "mp":
        dataDFnew = dataDF[["magnitude","phase","acc","gyr","label"]]
        
    elif modality == "ag":
        dataDFnew = dataDF[["acc","gyr","magnitude","phase","label"]]
        # print("get data from ag")
        
    elif modality == "mpraw":
        dataDF['ax'] = (dataDF['ax'] - dataDF['ax'].mean()) / dataDF['ax'].std()
        dataDF['ay'] = (dataDF['ay'] - dataDF['ay'].mean()) / dataDF['ay'].std()
        dataDF['az'] = (dataDF['az'] - dataDF['az'].mean()) / dataDF['az'].std()

        dataDF['gx'] = (dataDF['gx'] - dataDF['gx'].mean()) / dataDF['gx'].std()
        dataDF['gy'] = (dataDF['gy'] - dataDF['gy'].mean()) / dataDF['gy'].std()
        dataDF['gz'] = (dataDF['gz'] - dataDF['gz'].mean()) / dataDF['gz'].std()
        dataDFnew = dataDF[["magnitude","phase","ax","ay","az","gx","gy","gz","label"]]
        
    elif  modality == "agraw":
        dataDF['ax'] = (dataDF['ax'] - dataDF['ax'].mean()) / dataDF['ax'].std()
        dataDF['ay'] = (dataDF['ay'] - dataDF['ay'].mean()) / dataDF['ay'].std()
        dataDF['az'] = (dataDF['az'] - dataDF['az'].mean()) / dataDF['az'].std()

        dataDF['gx'] = (dataDF['gx'] - dataDF['gx'].mean()) / dataDF['gx'].std()
        dataDF['gy'] = (dataDF['gy'] - dataDF['gy'].mean()) / dataDF['gy'].std()
        dataDF['gz'] = (dataDF['gz'] - dataDF['gz'].mean()) / dataDF['gz'].std()
        dataDFnew = dataDF[["ax","ay","az","gx","gy","gz","magnitude","phase","label"]]
    else:
        dataDFnew = dataDF[["magnitude","phase","acc","gyr","label"]]
        assert False,"Please select right modality!"


    data = dataDFnew
    
    return data

        

class imp_DATA(BASE_DATA):
    
    def __init__(self, args):
        
        self.pos_filter = []
        self.sensor_filter = []
        self.selected_cols = None

        self.label_map = [ 
            (0, 'hand at rest'),
            (1, 'fist'),
            (2, 'wrist flexion'),
            (3, 'wrist extension'),
            (4, 'radial deviation'),
            (5, 'ulnar deviation'),
            (6, 'extended palm')
        ]

        self.drop_activities = []  

        self.train_keys = []
        self.vali_keys = []
        self.test_keys = []

        self.exp_mode = args.exp_mode
        self.split_tag = "sub"

        self.LOCV_keys = [
                            ['0_0_0', '0_0_1', '0_1_0', '0_1_1', '0_2_0', '0_2_1', '0_3_0', '0_3_1', '0_4_0', '0_4_1'],
                            ['1_0_0', '1_0_1', '1_1_0', '1_1_1', '1_2_0', '1_2_1', '1_3_0', '1_3_1', '1_4_0', '1_4_1'],
                            ['2_0_0', '2_0_1', '2_1_0', '2_1_1', '2_2_0', '2_2_1', '2_3_0', '2_3_1', '2_4_0', '2_4_1'],
                            ['3_0_0', '3_0_1', '3_1_0', '3_1_1', '3_2_0', '3_2_1', '3_3_0', '3_3_1', '3_4_0', '3_4_1'],
                            ['4_0_0', '4_0_1', '4_1_0', '4_1_1', '4_2_0', '4_2_1', '4_3_0', '4_3_1', '4_4_0', '4_4_1'],
                            ['5_0_0', '5_0_1', '5_1_0', '5_1_1', '5_2_0', '5_2_1', '5_3_0', '5_3_1', '5_4_0', '5_4_1'],
                            ['6_0_0', '6_0_1', '6_1_0', '6_1_1', '6_2_0', '6_2_1', '6_3_0', '6_3_1', '6_4_0', '6_4_1'],
                            ['7_0_0', '7_0_1', '7_1_0', '7_1_1', '7_2_0', '7_2_1', '7_3_0', '7_3_1', '7_4_0', '7_4_1'],
                            ['8_0_0', '8_0_1', '8_1_0', '8_1_1', '8_2_0', '8_2_1', '8_3_0', '8_3_1', '8_4_0', '8_4_1'],
                            ['9_0_0', '9_0_1', '9_1_0', '9_1_1', '9_2_0', '9_2_1', '9_3_0', '9_3_1', '9_4_0', '9_4_1']
                        ]
        self.all_keys = ['0_0_0', '0_0_1', '0_1_0', '0_1_1', '0_2_0', '0_2_1', '0_3_0',
             '0_3_1', '0_4_0', '0_4_1', '1_0_0', '1_0_1', '1_1_0', '1_1_1',
             '1_2_0', '1_2_1', '1_3_0', '1_3_1', '1_4_0', '1_4_1', '2_0_0',
             '2_0_1', '2_1_0', '2_1_1', '2_2_0', '2_2_1', '2_3_0', '2_3_1',
             '2_4_0', '2_4_1', '3_0_0', '3_0_1', '3_1_0', '3_1_1', '3_2_0',
             '3_2_1', '3_3_0', '3_3_1', '3_4_0', '3_4_1', '4_0_0', '4_0_1',
             '4_1_0', '4_1_1', '4_2_0', '4_2_1', '4_3_0', '4_3_1', '4_4_0',
             '4_4_1', '5_0_0', '5_0_1', '5_1_0', '5_1_1', '5_2_0', '5_2_1',
             '5_3_0', '5_3_1', '5_4_0', '5_4_1', '6_0_0', '6_0_1', '6_1_0',
             '6_1_1', '6_2_0', '6_2_1', '6_3_0', '6_3_1', '6_4_0', '6_4_1',
             '7_0_0', '7_0_1', '7_1_0', '7_1_1', '7_2_0', '7_2_1', '7_3_0',
             '7_3_1', '7_4_0', '7_4_1', '8_0_0', '8_0_1', '8_1_0', '8_1_1',
             '8_2_0', '8_2_1', '8_3_0', '8_3_1', '8_4_0', '8_4_1', '9_0_0',
             '9_0_1', '9_1_0', '9_1_1', '9_2_0', '9_2_1', '9_3_0', '9_3_1',
             '9_4_0', '9_4_1']
        
        
        

        self.sub_ids_of_each_sub = {}

        self.labelToId = {int(x[0]): i for i, x in enumerate(self.label_map)}
        self.all_labels = list(range(len(self.label_map)))
        self.drop_activities = [self.labelToId[i] for i in self.drop_activities]
        self.no_drop_activites = [item for item in self.all_labels if item not in self.drop_activities]


        self.modality ="mpraw"
        self.mergeKind = "arm"

        super(imp_DATA, self).__init__(args)



    

    def load_all_the_data(self,root_path):
        # all_data = []
        df_dict = {}

        for p_idx, participant in enumerate(sorted(os.listdir(root_path))):
            participant_path = os.path.join(root_path, participant)
            if not os.path.isdir(participant_path):
                continue

            for d_idx, day in enumerate(sorted(os.listdir(participant_path))):
                day_path = os.path.join(participant_path, day)
                if not os.path.isdir(day_path):
                    continue

                for s_idx in [0, 1]:
                    try:
     
                        data = load_data(day_path, modality=self.modality, mergeKind=self.mergeKind, session=s_idx)
                        # data = data.interpolate(method='linear', limit_direction='both')
                        
                        sub_id_str = f"{p_idx-1}_{d_idx-1}_{s_idx}"
                        print(f"Processing {day_path}, session {s_idx}: sub_id_str = {sub_id_str}")
                        data["sub"] = sub_id_str
                        data["sub_id"] = sub_id_str
 
                        self.sub_ids_of_each_sub[sub_id_str] = [sub_id_str]  

                        df_dict[sub_id_str] = data
                    except Exception as e:
                        print(f"Skipping {day_path}, session {s_idx}: {e}")

        df_all = pd.concat(df_dict.values())
        df_all = pd.concat(df_dict.values())
        df_all.reset_index(drop=True, inplace=True)

        # Downsampling
        index_list = list(np.arange(0, df_all.shape[0], 3))
        df_all = df_all.iloc[index_list]

        df_all = df_all.set_index('sub_id')
        df_all.rename(columns={'label': 'activity_id'}, inplace=True)
        df_all['activity_id'] = df_all['activity_id'].astype(int)

        if self.modality == "mp":
            col_names = ["magnitude", "phase", "acc", "gyr"]
        elif self.modality == "ag":
            col_names = ["acc", "gyr", "magnitude", "phase"]
        elif self.modality == "mpraw":
    
            col_names = ["magnitude", "phase", "ax", "ay", "az", "gx", "gy", "gz"]
        elif self.modality == "agraw":
        
            col_names = ["ax", "ay", "az", "gx", "gy", "gz", "magnitude", "phase"]
        else:
            raise ValueError("Please select right modality!")
        
        df_all = df_all[col_names + ['sub', 'activity_id']]

        data_y = df_all['activity_id']
        data_x = df_all.drop(columns=['activity_id']).reset_index()
    

        return data_x,data_y


   