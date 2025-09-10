from utils import cached_property, static_init, hartree_in_kcal_per_mol, get_atom_symbol_from_charge
import os
from os.path import join
import numpy as np
import yaml
import h5py
from pprint import pprint


class OrbformerRun:
    """
    A class to extract data of a single orbformer run (training or evaluation).
    Pass the path to the working directory of the run that has a sub directory "training"
    """

    def __init__(self, dir):
        self.dir = join(dir, 'training')
        self._atoms_energy = None
        self._atoms_ref_energy = None

        with open(join(self.dir, 'config.yaml')) as f:
            config = yaml.safe_load(f)
        
        self._is_evaluation = config['args']['test']

        # get ref_energy and charges from yaml
        dataset_path = config['args']['dataset']    

        # get the one yaml file that has the reference energy
        orbformer_install_dir = '/storage/mi/eisslem99/peracutor/oneqmc/stable/'
        dataset_files = os.listdir(join(orbformer_install_dir, 'data', dataset_path))
        ref_yamls = list(filter(lambda x: '.yaml' in x, dataset_files))
        assert(len(ref_yamls) == 1)

        # load the reference yaml file
        yaml_path = join(orbformer_install_dir, 'data', dataset_path, ref_yamls[0])
        with open(yaml_path) as f:
            yaml_dict = yaml.safe_load(f)

        #retrieve reference energy
        self._ref_energy = yaml_dict['extras']['reference_energy']
        
        self._ref_energy_source = yaml_dict['extras']['reference_energy_source']

        self.charges = yaml_dict['charges']    
    
     
    @property
    def ref_energy_source(self):
        return self._ref_energy_source

    @property
    def ref_energy(self):
        return self._ref_energy
    
    @cached_property
    def energies(self):        
        with h5py.File(join(self.dir, "result.h5"), 'r', swmr=True) as result:
            return np.array(result['metrics']['E_loc']['mean_elec'])

    @cached_property
    def energy_ewm(self):
        with h5py.File(join(self.dir, "result.h5"), 'r', swmr=True) as result:
            return np.array(result['metrics']['E_loc']['mean']['ewm'])

    @cached_property
    def energy_ewm_vs_ref(self):       
        with h5py.File(join(self.dir, "result.h5"), 'r', swmr=True) as result:
            return np.array(result['metrics']['E_ewm_vs_ref']['mae']) * hartree_in_kcal_per_mol            

    @cached_property
    def energy_mean(self):
        assert(self._is_evaluation)
        return np.mean(self.energies)
    
    @cached_property
    def smpl_error(self):
        assert(self._is_evaluation)
        return self.energies.mean(0).std() / 2 * hartree_in_kcal_per_mol
    
    @cached_property
    def deviation_absolute_energy(self):
        assert(self._is_evaluation)
        return (self._energy_mean - self.ref_energy) * hartree_in_kcal_per_mol   
    
    def get_atoms_energy_and_ref(self):
        assert('Nemec' in self.dir)
        from moleculetraining import MoleculeTraining
        
        atom_symbols = list(map(get_atom_symbol_from_charge, self.charges))
        atoms_dir = '/srv/data/eisslem99/oneqmcdata/trainings/atoms/'

        atoms_ref_energy = 0       
        atoms_energy = 0

        for atom_symbol in atom_symbols:
            if atom_symbol == 'H':
                atoms_ref_energy += -0.5
                atoms_energy += -0.5
                continue
            
            atom = MoleculeTraining(join(atoms_dir, atom_symbol))
            atoms_ref_energy += atom[atom.eval_points[-1]].ref_energy
            atoms_energy += atom[atom.eval_points[-1]].energy_mean
        
        self._atoms_ref_energy = atoms_ref_energy
        self._atoms_energy = atoms_energy
    
    @property
    def atoms_ref_energy(self):        
        if self._atoms_ref_energy is None:
            self.get_atoms_energy_and_ref()

        return self._atoms_ref_energy

    @property
    def atoms_energy(self):
        if self._atoms_energy is None:
            self.get_atoms_energy_and_ref()
        
        return self._atoms_energy    
    
    @property
    def atomization_energy(self):
        # use reference energy of the atoms (as Frank advised) --> deviation of atomization and absolute energy will be the same
        return self.atoms_ref_energy - self.energy_mean # self.atoms_energy
    
    @property
    def ref_atomization_energy(self):
        assert(self.atoms_ref_energy > self.ref_energy)
        return self.atoms_ref_energy - self.ref_energy
    
    @property
    def deviation_atomization_energy(self):
        return (self.ref_atomization_energy - self.atomization_energy) * hartree_in_kcal_per_mol
       

    def print_config(self):
        with open(join(self.dir, 'config.yaml')) as f:
            config = yaml.safe_load(f)

        pprint(config['args'])


@static_init
class OrbformerRunDict(dict):
    
    @classmethod
    def static_init(cls):
        # add all properties of OrbformerRun to OrbformerRunDict
        orbformer_run_properties = [name for name, attr in vars(OrbformerRun).items() if isinstance(attr, property)]        
        for prop in orbformer_run_properties:
            
            # for each property of OrbformerRun, the corresponding OrbformerRunDict property returns a tuple
            # that holds the list of run identifiers and the list with the corr. property for each run
            @cached_property
            def get_property_for_all_runs(self):
                properties = np.array([getattr(run, prop) for run in self.values()])
                return (np.array(list(self.run_identifiers())), properties)
            
            setattr(cls, prop, get_property_for_all_runs)

    def run_identifiers(self):
        return self.keys()