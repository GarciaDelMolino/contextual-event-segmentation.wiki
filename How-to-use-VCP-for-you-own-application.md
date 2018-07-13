Load the trained model (download the model architecture and weights [here](http://dx.doi.org/10.17632/ktps5my69g.1)):
```
from CES import init_model
K.clear_session()
model, params = init_model("path_to_VCP_without_extension")  % eg. "models/VCP"
```

Define you own VCP model:
```
from CES import VCP, params_VCP
params = params_VCP()

% You can modify the parameters:
params['representation_dim'] = [1024, 512]  % Two LSTM layers of 1024 and 512 neurons, respectively
params['timesteps'] = [1, 20]  % The autoencoder sees N=1 inputs before starting the conditional prediction of M=20 samples. 

% Init your model:
model = VCP(params=params,
	    	save_filepath="your_destination_folder")
```

Train the VCP model, either from scratch or from a pre-loaded model:
```
% Set as many callbacks as you wish, e.g.:
from keras.callbacks import ReduceLROnPlateau, ModelCheckpoint
from CES.training_utils import EarlyStoppingTH
model.weight_save_callback = ModelCheckpoint(model.params['log_dir'] + '.{epoch:d}.hdf5')
model.other_callbacks = [ReduceLROnPlateau(monitor='loss',
                                           factor=0.5),
                         EarlyStoppingTH(monitor='val_loss')]

% Train the model:
model.train_model()
```

Save the trained weights:
```
model.save_model(model.params['log_dir'] + '_weights', only_w=True)
```
