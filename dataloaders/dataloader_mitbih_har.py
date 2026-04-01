import os
import numpy as np
import pandas as pd
import wfdb

from dataloaders.dataloader_base import BASE_DATA

class MITBIH_HAR_DATA(BASE_DATA):
    """
    MITBIH Arrhythmia Dataset Loader (Binary: Normal vs Abnormal)
    """

    def __init__(self, args):
        self.col_names = ['signal_mlII', 'signal_V1']

        self.records = [
            '100', '101', '102', '103', '104', '105', '106', '107', '108', '109',
            '111', '112', '113', '114', '115', '116', '117', '118', '119',
            '121', '122', '123', '124', '200', '201', '202', '203', '205', '207', '208',
            '209', '210', '212', '213', '214', '215', '217', '219', '220', '221',
            '222', '223', '228', '230', '231', '232', '233', '234'
        ]

        self.label_map = [
            (0, 'normal'),
            (1, 'abnormal')
        ]

        self.all_labels = [0, 1]
        self.drop_activities = []
        self.no_drop_activities = self.all_labels
        self.no_drop_activites = self.all_labels

        self.sub_ids_of_each_sub = {}

        self.train_keys = []
        self.test_keys = []
        self.vali_keys = []

        self.exp_mode = args.exp_mode
        self.split_tag = "sub"

        self.LOCV_keys = [
            ['100', '101', '102', '103'], ['104', '105', '106', '107'], ['108', '109', '111', '112'],
            ['113', '114', '115', '116'], ['117', '118', '119', '121'], ['122', '123', '124', '200'],
            ['201', '202', '203', '205'], ['207', '208', '209', '210'], ['212', '213', '214', '215'],
            ['217', '219', '220', '221'], ['222', '223', '228', '230'], ['231', '232', '233', '234']
        ]
        

        self.all_keys = self.records

        super(MITBIH_HAR_DATA, self).__init__(args)

    def load_all_the_data(self, root_path):
        print(" ----------------------- load all the MIT-BIH data -------------------")

        df_dict = {}

        for record in self.records:
            print(f"Processing record {record}")

            record_path = os.path.join(root_path, record)
            signals, fields = wfdb.rdsamp(record_path)
            annotation = wfdb.rdann(record_path, 'atr')

            sub = record

            record_rows = []
            for sample, symbol in zip(annotation.sample, annotation.symbol):
                if 0 <= sample < len(signals):
                    # 🔔 Binary label: 0 = normal ('N'), 1 = abnormal (everything else)
                    label = 0 if symbol == 'N' else 1
                    row = {
                        'signal_mlII': signals[sample, 0],
                        'signal_V1': signals[sample, 1],
                        'sub_id': sub,
                        'sub': sub,
                        'activity_id': label
                    }
                    record_rows.append(row)

            if sub not in self.sub_ids_of_each_sub:
                self.sub_ids_of_each_sub[sub] = []
            self.sub_ids_of_each_sub[sub].append(sub)

            sub_data = pd.DataFrame(record_rows)
            df_dict[sub] = sub_data

        df_all = pd.concat(df_dict)
        df_all.reset_index(drop=True, inplace=True)
        df_all = df_all.set_index('sub_id')

        df_all = df_all[self.col_names + ["sub", "activity_id"]]

        data_y = df_all["activity_id"]
        data_x = df_all.drop(columns=["activity_id"]).reset_index()

        # print("Data loaded successfully.")
        # print(f"Subjects found: {data_x['sub'].unique()}")
        # print(f"Binary classes found: {set(data_y)}")
        # print(f"Class distribution:\n{data_y.value_counts()}")

        return data_x, data_y


# import os
# import numpy as np
# import pandas as pd
# import wfdb

# from dataloaders.dataloader_base import BASE_DATA

# class MITBIH_HAR_DATA(BASE_DATA):
#     """
#     MITBIH Arrhythmia Dataset Loader
#     """

#     def __init__(self, args):
#         self.col_names = ['signal_mlII', 'signal_V1']

#         self.records = [
#             '100', '101', '102', '103', '104', '105', '106', '107', '108', '109',
#             '111', '112', '113', '114', '115', '116', '117', '118', '119',
#             '121', '122', '123', '124', '200', '201', '202', '203', '205', '207', '208',
#             '209', '210', '212', '213', '214', '215', '217', '219', '220', '221',
#             '222', '223', '228', '230', '231', '232', '233', '234'
#         ]


#         # self.file_encoding = {rec: idx+1 for idx, rec in enumerate(self.records)}
#         self.file_encoding = {
#             '100': 1, '101': 2, '102': 3, '103': 4, '104': 5, '105': 6, '106': 7, '107': 8, '108': 9,
#             '109': 10, '111': 11, '112': 12, '113': 13, '114': 14, '115': 15, '116': 16, '117': 17,
#             '118': 18, '119': 19, '121': 20, '122': 21, '123': 22, '124': 23, '200': 24, '201': 25,
#             '202': 26, '203': 27, '205': 28, '207': 29, '208': 30, '209': 31, '210': 32, '212': 33,
#             '213': 34, '214': 35, '215': 36, '217': 37, '219': 38, '220': 39, '221': 40, '222': 41,
#             '223': 42, '228': 43, '230': 44, '231': 45, '232': 46, '233': 47, '234': 48
#         }


#         self.activity_id = { 
#             'N': 0, 'L': 1, 'R': 2, 'A': 3, 'a': 4, 'J': 5, 'S': 6,
#             'V': 7, 'F': 8, 'e': 9, 'j': 10, 'E': 11, '/': 12, 'f': 13,
#             'x': 14, 'Q': 15, '|': 16
#         }

#         self.label_map = [(v, k) for k, v in self.activity_id.items()]

#         self.labelToId = {v: v for v in self.activity_id.values()} 
#         self.all_labels = list(self.activity_id.values())
#         self.drop_activities = [] 
#         self.no_drop_activities = [item for item in self.all_labels if item not in self.drop_activities]
#         self.no_drop_activites = self.no_drop_activities

#         self.sub_ids_of_each_sub = {}

#         self.train_keys = []
#         self.test_keys = []
#         self.vali_keys = [] 

#         self.exp_mode = args.exp_mode
#         self.split_tag = "sub"

#         self.LOCV_keys = [
#             ['100', '101', '102', '103'], ['104', '105', '106', '107'], ['108', '109',
#             '111', '112'],[ '113', '114', '115', '116'],[ '117', '118', '119',
#             '121'], ['122', '123', '124', '200'],[ '201', '202', '203', '205'],[ '207', '208',
#             '209', '210'], ['212', '213', '214', '215'],[ '217', '219', '220', '221'],
#             ['222', '223', '228', '230'], ['231', '232', '233', '234']
#         ]#[[k] for k in self.file_encoding.values()]
#         self.all_keys = [
#             '100', '101', '102', '103', '104', '105', '106', '107', '108', '109',
#             '111', '112', '113', '114', '115', '116', '117', '118', '119',
#             '121', '122', '123', '124', '200', '201', '202', '203', '205', '207', '208',
#             '209', '210', '212', '213', '214', '215', '217', '219', '220', '221',
#             '222', '223', '228', '230', '231', '232', '233', '234'
#         ]


#         super(MITBIH_HAR_DATA, self).__init__(args)

#     def load_all_the_data(self, root_path):
#         print(" ----------------------- load all the MIT-BIH data -------------------")

#         df_dict = {}

#         for record in self.records:
#             print(f"Processing record {record}")

#             record_path = os.path.join(root_path, record)
#             signals, fields = wfdb.rdsamp(record_path)
#             annotation = wfdb.rdann(record_path, 'atr')

         
#             sub = self.file_encoding[record]  
#             record_rows = []
#             for sample, symbol in zip(annotation.sample, annotation.symbol):
#                 if symbol in self.activity_id and 0 <= sample < len(signals):
#                     row = {
#                         'signal_mlII': signals[sample, 0],
#                         'signal_V1': signals[sample, 1],
#                         'sub_id': sub,  
#                         'sub': sub,     
#                         'activity_id': self.activity_id[symbol]
#                     }
#                     record_rows.append(row)

#             if sub not in self.sub_ids_of_each_sub:
#                 self.sub_ids_of_each_sub[sub] = []
#             self.sub_ids_of_each_sub[sub].append(sub)

#             print("sub_ids_of_each_sub contents:")
#             for k, v in self.sub_ids_of_each_sub.items():
#                 print(f"Sub {k}: {v}")

#             sub_data = pd.DataFrame(record_rows)
#             df_dict[sub] = sub_data

#         df_all = pd.concat(df_dict)
#         df_all.reset_index(drop=True, inplace=True)

#         df_all = df_all.set_index('sub_id')

#         df_all["activity_id"] = df_all["activity_id"].map(self.labelToId)

#         df_all = df_all[self.col_names + ["sub", "activity_id"]]

#         data_y = df_all.iloc[:, -1]  
#         data_x = df_all.iloc[:, :-1] 
        

#         data_x = data_x.reset_index()  
#         print(data_x)
#         print(data_x['sub'].unique())
#         print(set(data_y))

#         return data_x, data_y
