import os
import pickle
from typing import Any

from src.data.base import BaseDataset
from src.data.gqa.generate import generate_pyg_dataset, filter_question_forms
from src.data.gqa.args import get_args

class CLEGRFactsDataset(BaseDataset):
    def __init__(
        self,
        root: str,
        transform=None,
        force_reload: bool = False,
        preprocessor_llm: Any = None,
    ):
        self.draw_dir = os.path.join(root, 'clegr-facts', 'drawings')
        super().__init__(
            dataset_name="clegr-facts",
            root=root,
            transform=transform,
            force_reload=force_reload,
        )
        self.type = "factual_recall"
        self.preprocessor_llm = preprocessor_llm
        # Load processed data
        self.load(self.processed_paths[0])
        self.mappers = pickle.load(open(self.processed_paths[1], "rb"))
        
    @property
    def processed_file_names(self) -> list[str]:
        return ["data_list.pt", "mappers.pkl"]
    
    def process(self):
        args = get_args()
        setattr(args, "group", "NodePropertyAlignment")
        forms_to_use = filter_question_forms(args)
        dataset, feature_mappers = generate_pyg_dataset(
            args=args,
            forms_to_use=forms_to_use,
            output_dir=self.draw_dir
        )
        
        print("Dataset loaded")
        print(len(dataset))
        print(dataset[0])
        
        # Save the dataset
        self.save(
            dataset,
            self.processed_paths[0],
        )
        
        # Save the mappers
        with open(self.processed_paths[1], "wb") as f:
            pickle.dump(feature_mappers, f)
        
    def split(self, seed, split_ratio = (0.6, 0.2, 0.2)):
        return super().split(seed, split_ratio)
