from utils import cached_property
from orbformerrun import OrbformerRun, OrbformerRunDict
import os
from os.path import join
import numpy as np
import h5py
import yaml
import re
from pprint import pprint
import datetime

class MoleculeTraining:
    """
    A class to extract data of an orbformer training with evaluations.
    Pass the path to the working directory of the run that contains a sub directory "training" 
    and optionally contains evaluation directories called "eval_chkpt-{steps}.pt"
    """

    def __init__(self, dir):
        self.dir = dir
        self._train_time = None
        
        if not hasattr(self, 'mol_name'):
            self.mol_name = os.path.basename(dir)

        eval_dirs = list(filter(lambda subdir: 'eval_' in subdir and not '0-shot' in subdir, os.listdir(self.dir)))        

        eval_points = [int(re.match(r'(?:eval_chkpt-)(\d+)(?:\.pt)', dir).group(1)) for dir in eval_dirs]        
        eval_points.sort()

        self.eval_points = np.array(eval_points)
        
        # if self.dir is a zero shot directory, no training happened and self.dir is the corresponding evaluation dir - set extractor to self.dir
        if ('0-shot' in self.dir):
            assert(len(self.eval_points) == 0)
            self.evals = {0: OrbformerRun(self.dir)}
            self.eval_points = [0]
            self.training = None
            return

        # get the evaluation runs contained in self.dir for the corresp. checkpoints
        evals = {}
        for eval_point in self.eval_points:
            evals[eval_point] = OrbformerRun(join(self.dir, f'eval_chkpt-{eval_point}.pt'))        
        
        self.evals = OrbformerRunDict(evals)        

        self.training = OrbformerRun(self.dir)

        # contained in self.dir can be sp-trainings - set up 
        finetune_dirs = list(filter(lambda subdir: 'sp-training' in subdir, os.listdir(self.dir)))
        finetune_ints = [int(re.match(r'(?:sp-training_chkpt-)(\d+)(?:\.pt)', dir).group(1)) for dir in finetune_dirs]        
        finetune_ints.sort()
        finetunes = {}
        for ft in finetune_ints:
            finetunes[ft] = MoleculeTraining(join(self.dir, f'sp-training_chkpt-{ft}.pt'))
        
        self.finetunes = finetunes    
        
        
    def print_config(self):
        with open(join(self.dir, 'training/config.yaml')) as f:
            config = yaml.safe_load(f)

        pprint(config['args'])

    @cached_property
    def dataset_size(self):
        with open(join(self.dir, 'training/config.yaml')) as f:
            config = yaml.safe_load(f)
        
        dataset_dir = config['args']['dataset']
        dataset_dir = join('/storage/mi/eisslem99/peracutor/oneqmc/stable/data/', dataset_dir)
        
        size = 0
        for entry in os.listdir(dataset_dir):
            _, ext = os.path.splitext(entry)
            if (ext == '.yaml'):
                size += 1
                continue
            
            if (ext == '.json'):
                with open(join(dataset_dir, entry)) as f:
                    geom_data = yaml.safe_load(f)
                    size += len(geom_data.keys())

        return size        


    # if the training wasn't in one go, this (probably) doesn't give the true total training time for all steps, but only the latest added steps
    @cached_property
    def train_time(self):   
        assert (not ('zero-shot' in self.dir or '0-shot' in self.dir))

        with h5py.File(join(self.dir, "training/result.h5"), 'r', swmr=True) as train_result:
                start_time = train_result.attrs['start_time']
                start_time = datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S.%f')

                stop_time = train_result.attrs['stop_time']
                stop_time = datetime.strptime(stop_time, '%Y-%m-%d %H:%M:%S.%f')
                
                self._train_time = str(stop_time - start_time)        

    def __getitem__(self, key):
        assert(key in self.eval_points)
        return self.evals[key]