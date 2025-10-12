
from pathlib import Path
def get_config():
    return{
        'batch_size':8,
        'num_epochs':20,
        'lr':0.0001,
        'seq_len':350,
        'd_model':512,
        'lang1':'en',
        'lang2':'it',
        'model_folder':"weights",   # renamed
        'model_basename': "tmodel_", # renamed
        'preload':None,
        'tokenizer_file': "tokenizer_{0}.json",
        'experiment_name':"runs/tmodel",
    }


def get_weights_path(config,epoch:str):
    model_folder =config['model_folder']
    model_basename = config['model_basename']
    model_filename = f"{model_basename}_epoch{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)
