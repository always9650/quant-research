import numpy as np
from modules.processors.base_processor import DataProcessorBase

class WindowSize7(DataProcessorBase):
    def process(self, data):
        # Process data with a window size of 7
        processed_data = np.array(data).reshape(-1, 12)
        processed_data = processed_data[:, 1:5]
        return processed_data

    def get_last_close(self, data):
        print(data)
        data = np.array(data).reshape(-1, 12)
        return data[-1, 4]