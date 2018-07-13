If you want to execute CES on your own lifelogs (the images and ground truth, if available), make sure you modify L.47ff of `extraction_utils.py` to match the names of your data folder structure. 

1. Extract the visual features for your lifelog (if the ground Truth is not available, set `gt_path=None`).:
```
from CES.extraction_utils import dataset_structure, extract_data_DB
dataset = dataset_structure("path_to_your_lifelogs",
                            dataset_filename='TestDB.npz',
                            gt_path=path + 'GTfile')
features = next(extract_data_DB(dataset, return_feat=True))
```

2. Load the VCP model:
```
from CES import init_model
K.clear_session()
model, params = init_model("path_to_VCP_without_extension")  % eg. "models/VCP"
```

3. Get the visual context:
```
from CES.testing_utils import get_visual_context
embedded_seqFfromP, embedded_seqPfromF = get_visual_context(model,
                                                            params,
                                                            features[:, 4:])
```

4. Find local maximas, and filter the event boundaries:
```
from CES.testing_utils import boundary_prediction
prediction = boundary_prediction(embedded_seqFfromP,
                                 embedded_seqPfromF,
                                 order=5)
```

6. Create a csv file with as many rows as events, with each event's frames IDs in the corresponding row:
```
from testing_utils import write_csv
write_csv("events.csv", prediction, features[:, :4], dataset)
```

5. If ground truth is available, you can evaluate the performance:
```
import numpy as np
from CES.testing_utils import evaluation_measures
scores = evaluation_measures(y_pred=prediction, y_gt=features[:, 3], win=5)
print scores.f_measure(), scores.get_precision(), scores.get_recall()])
```