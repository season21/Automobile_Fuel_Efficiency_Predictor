import h5py
import numpy as np
import shutil
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'mpg_model.h5')
backup_path = model_path + '.bak'

if not os.path.exists(model_path):
    print(f"Model file not found: {model_path}")
    raise SystemExit(1)

shutil.copy2(model_path, backup_path)
print(f"Backup created at: {backup_path}")

modified = []
with h5py.File(model_path, 'r+') as f:
    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset) and name.startswith('model_weights/'):
            lname = name.split('/')[-1]
            if lname in ('mean', 'moving_mean', 'variance', 'moving_variance'):
                if obj.shape == ():
                    modified.append(name)
    
    f.visititems(visitor)

    if not modified:
        print('No scalar normalization weights found that need fixing.')
    else:
        print('Datasets to modify:')
        for name in modified:
            print(' -', name)
            parent_path = '/'.join(name.split('/')[:-1])
            ds_name = name.split('/')[-1]
            parent = f[parent_path]
            # read scalar value
            val = parent[ds_name][()]
            # delete old dataset
            del parent[ds_name]
            # create new dataset with shape (1,)
            parent.create_dataset(ds_name, data=np.array([val]))
        print('Modifications complete. Please re-run your app to test.')
