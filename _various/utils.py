from math import ceil
import os
import re
import h5py

#from scipy.constants import physical_constants, calorie, Avogadro
#hartree_in_J = physical_constants['Hartree energy'][0]
#hartree_in_kcal_per_mol = hartree_in_J * Avogadro / (1000 * calorie) # calorie is in Joules
hartree_in_kcal_per_mol = 627.509391  # same as Nemec

def _on_import():
    print("Current working directory: ", os.getcwd())

_on_import()

class cached_property(property):
    def __init__(self, func):
        super().__init__(func)
        self.attr_name = func.__name__

    def __get__(self, instance, owner=None):
        if instance is None:
            return self

        # Initialize cache dict if not present
        if not hasattr(instance, '_cached_properties'):
            instance._cached_properties = {}

        # Return cached value if available
        if self.attr_name in instance._cached_properties:
            return instance._cached_properties[self.attr_name]

        # Otherwise, compute and cache it
        value = super().__get__(instance, owner)
        instance._cached_properties[self.attr_name] = value
        return value

def static_init(cls):
    if hasattr(cls, "static_init"):
        cls.static_init()
    return cls

def h5_tree(val, pre=''):
    if isinstance(val, str):
        with h5py.File(val, 'r', swmr=True) as h5file:
            return h5_tree(h5file)

    items = len(val)
    for key, val in val.items():
        items -= 1
        if items == 0:
            # the last item
            if type(val) == h5py._hl.group.Group:
                print(pre + '└── ' + key)
                h5_tree(val, pre+'    ')
            else:
                try:
                    print(pre + '└── ' + key + ' (%d)' % len(val))
                except TypeError:
                    print(pre + '└── ' + key + ' (scalar)')
        else:
            if type(val) == h5py._hl.group.Group:
                print(pre + '├── ' + key)
                h5_tree(val, pre+'│   ')
            else:
                try:
                    print(pre + '├── ' + key + ' (%d)' % len(val))
                except TypeError:
                    print(pre + '├── ' + key + ' (scalar)')

class StopExecution(Exception):
    def _render_traceback_(self):
        return []

def ex():
    raise StopExecution


def get_charges_dict():
    core_charge = {
        'H': 1,
        'He': 2,
        'Li': 3,
        'Be': 4,
        'B': 5,
        'C': 6,
        'N': 7,
        'O': 8,
        'F': 9,
        'Ne': 10,
        'Na': 11,
        'Mg': 12,
        'Al': 13,
        'Si': 14,
        'P': 15,
        'S': 16,
        'Cl': 17,
        'Ar': 18
    }
    return core_charge

def get_atom_symbol_from_charge(charge):
    return list(get_charges_dict().keys())[charge - 1]

def parse_formula(formula):    
    """
    Parses a chemical formula like 'C2H2' or 'H2O' into a list of core charges.
    """
    core_charge = get_charges_dict()
    # Regular expression for parsing elements and counts
    pattern = re.compile(r'([A-Z][a-z]?)(\d*)')
    matches = pattern.findall(formula)
    
    charges = []
    for (element, count) in matches:
        if element not in core_charge:
            raise ValueError(f"Unknown element: {element}")
        n = int(count) if count else 1
        charges.extend([core_charge[element]] * n)
    return charges

def format_uncertainty(value, uncertainty):
    # Determine the number of significant figures for the uncertainty
    uncertainty_sig_figs = 1
    u = uncertainty
    while u < 1.5:
        u *= 10
        uncertainty_sig_figs += 1        
    
    # Round the value to the same number of decimal places as the uncertainty
    rounded_value = round(value, uncertainty_sig_figs - 1)
    
    # Format the output
    if uncertainty >= 1:
        formatted_value = f"{int(rounded_value)}({int(ceil(uncertainty))})"
    else:
        formatted_value = f"{rounded_value:.{uncertainty_sig_figs-1}f}({int(ceil(uncertainty*10**(uncertainty_sig_figs-1)))})"        
    
    return formatted_value
