import torch
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader   ,random_split

from dataset import BilingualDataset ,causal_mask
from model import build_transformer

from config import get_weights_path ,get_config


from  datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

from torch.utils.tensorboard import SummaryWriter

import warnings
from tqdm import tqdm


from pathlib import Path

def get_all_sentences(ds,lang):
    for example in ds:
        yield example['translation'][lang]

def get_or_build_tokenizer(config,ds,lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()

        trainer = WordLevelTrainer(special_tokens=["[UNK]","[PAD]","[SOS]","[EOS]"],min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(ds,lang) ,trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer


def get_ds(config):
    raw_ds = load_dataset('opus_books',f"{config['lang1']}-{config['lang2']}",split='train')
    # raw_ds = raw_ds.train_test_split(test_size=0.1)

    tokernizer_lang1 = get_or_build_tokenizer(config,raw_ds,config['lang1'])
    tokernizer_lang2 = get_or_build_tokenizer(config,raw_ds,config['lang2'])

    train_ds_size = int(len(raw_ds)*0.9)
    val_ds_size = len(raw_ds) - train_ds_size
    train_ds_row ,val_ds_row =random_split(raw_ds, [train_ds_size, val_ds_size])

    train_ds = BilingualDataset(train_ds_row,tokernizer_lang1,tokernizer_lang2,config['lang1'],config['lang2'],config['seq_len'])
    val_ds = BilingualDataset(val_ds_row,tokernizer_lang1,tokernizer_lang2,config['lang1'],config['lang2'],config['seq_len'])

    max_len_src =0
    max_len_tgt =0

    for item in raw_ds:
        src_text = tokernizer_lang1.encode(item['translation'][config['lang1']]).ids
        tgt_text = tokernizer_lang2.encode(item['translation'][config['lang2']]).ids
        max_len_src = max(max_len_src,len(src_text))
        max_len_tgt = max(max_len_tgt,len(tgt_text))

    print(f"max_len_src :{max_len_src} ") 
    print(f"max_len_tgt :{max_len_tgt} ")

    train_dataloader = DataLoader(train_ds,batch_size=config['batch_size'],shuffle=True)
    val_dataloader = DataLoader(val_ds,batch_size=1 ,shuffle=False)   

    return train_dataloader,val_dataloader,tokernizer_lang1,tokernizer_lang2


def get_model(config,tgt_vocab_size,src_vocab_size):
    model = build_transformer(
        src_vocab_size,
        tgt_vocab_size,
        config['seq_len'],
        config['seq_len'],
        config['d_model'],
    )
    return model

def train_model(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    Path(config['model_folder']).mkdir(parents=True,exist_ok=True)

    train_dataloader,val_dataloader,tokernizer_lang1,tokernizer_lang2 = get_ds(config)
    model = get_model(config,tokernizer_lang2.get_vocab_size(),tokernizer_lang1.get_vocab_size())

    writer = SummaryWriter(config['experiment_name'])

    optimizer = torch.optim.Adam(model.parameters(),lr=config['lr'] ,eps=1e-9)

    initial_epoch =0
    global_step =0
    if config['preload']:
        model_filename = get_weights_path(config,config['preload'])
        print(f"Loading model from {model_filename}")
        state = torch.load(model_filename)
        initial_epoch = state['epoch'] +1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state['global_step']

    loss_fn = nn.CrossEntropyLoss(ignore_index=tokernizer_lang1.token_to_id('[PAD]'),label_smoothing=0.1)
    loss_fn = loss_fn.to(device)
    
    for epoch in range(initial_epoch,   config['num_epochs']):
        model.train()
        batch_iterater =tqdm(train_dataloader ,desc=f'Processing epoch{epoch: 02d}')
        for batch in batch_iterater:
            encoder_input =batch['encoder_input'].to(device)
            decoder_input =batch['decoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)

            encoder_output = model.encode(encoder_input ,encoder_mask)
            decoder_output = model.decode(encoder_output ,encoder_mask,decoder_input ,decoder_mask)
            proj_ouput = model.project(decoder_output)

            lable = batch['label'].to(device)

            loss = loss_fn(proj_ouput.view(-1,tokernizer_lang2.get_vocab_size()) ,lable.view(-1))
            batch_iterater.set_postfix({f"loss" :f"{loss.item():6.3f}"})

            writer.add_scalar('train loss', loss.item() ,global_step)
            writer.flush()

            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            global_step +=1


        model_filename =get_weights_path(config, f'{epoch:02d}')
        torch.save({
                'epoch' :epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict' :optimizer.state_dict(),
                'global_step':global_step,

        },model_filename)

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    config =get_config()

    train_model(config)










    
    