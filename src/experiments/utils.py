from constants import DESCRIPTIONS
import pickle

def get_descriptions(descriptions_file=DESCRIPTIONS):
    fn = descriptions_file
    descriptions = {}
    f = open(fn, "r")
    for i in f.readlines():
        l = i.split(" ")
        if(len(l) == 1):
            continue
        descriptions[l[0].strip().strip("\tA")] = " ".join(l[1:]).strip()
    return descriptions

def load_data(f):
    f = open(f, "rb")
    return pickle.load(f)