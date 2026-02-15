import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
from collections import Counter
import re

# -----------------
# Config
# -----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

embedding_dim = 256
hidden_size = 512
epochs = 3000  # Reduced for faster training
initial_teacher_forcing = 0.9
learning_rate = 0.001
SOS_token = 0
EOS_token = 1
PAD_token = 2
UNK_token = 3
max_input_len = 25
max_output_len = 30

# -----------------
# Dataset
# -----------------
english_sentences = [
    # Basic greetings
    "hello", "hi", "hey", "good morning", "good afternoon", "good evening", "good night",
    "how are you", "how do you do", "what's up", "how is it going", "nice to meet you",

    # Extended phrases
    "hello my friend", "hello everyone", "good morning everyone", "good night everyone",
    "how are you doing", "how are you today", "how are you feeling",
    "thank you very much", "thanks a lot", "many thanks to you",

    # Questions
    "what is your name", "what is his name", "what is her name", "what is their name",
    "where are you from", "where is he from", "where is she from",
    "how old are you", "what is your age", "how old is he", "how old is she",
    "what time is it", "what is the time", "can you tell me the time",

    # Needs and requests
    "i need help", "i need water", "i need food", "i need money",
    "i need water and food", "i need help and money", "i need food and water",
    "can you help me", "please help me", "could you help me", "i need your help",

    # Locations
    "where is the hotel", "where is the nearest hotel", "where is the hospital",
    "where is the nearest hospital", "where is the restaurant", "where is the bathroom",

    # Personal information
    "my name is", "my name is john", "my name is mary", "my name is alex",
    "i am from", "i am from india", "i am from america", "i am from london",

    # Common combinations
    "how much does this cost", "how much is this", "what is the price",
    "how much does that cost", "how much is that book", "how much is this pen",
]

hindi_sentences = [
    # Basic greetings
    "नमस्ते", "नमस्कार", "हेलो", "सुप्रभात", "शुभ दोपहर", "शुभ संध्या", "शुभ रात्रि",
    "आप कैसे हैं", "आप कैसे हो", "क्या हाल है", "कैसे चल रहा है", "आपसे मिलकर खुशी हुई",

    # Extended phrases
    "नमस्ते मेरे दोस्त", "नमस्ते सभी को", "सुप्रभात सभी को", "शुभ रात्रि सभी को",
    "आप कैसे हो", "आप आज कैसे हैं", "आप कैसा महसूस कर रहे हैं",
    "बहुत बहुत धन्यवाद", "बहुत शुक्रिया", "आपका बहुत धन्यवाद",

    # Questions
    "आपका नाम क्या है", "उसका नाम क्या है", "उसका नाम क्या है", "उनका नाम क्या है",
    "आप कहाँ से हैं", "वह कहाँ से है", "वह कहाँ से है",
    "आपकी उम्र क्या है", "आपकी आयु क्या है", "उसकी उम्र क्या है", "उसकी उम्र क्या है",
    "क्या समय हुआ है", "समय क्या है", "क्या आप मुझे समय बता सकते हैं",

    # Needs and requests
    "मुझे मदद चाहिए", "मुझे पानी चाहिए", "मुझे खाना चाहिए", "मुझे पैसे चाहिए",
    "मुझे पानी और खाना चाहिए", "मुझे मदद और पैसे चाहिए", "मुझे खाना और पानी चाहिए",
    "क्या आप मेरी मदद कर सकते हैं", "कृपया मेरी मदद करें", "क्या आप मेरी सहायता कर सकते हैं", "मुझे आपकी मदद चाहिए",

    # Locations
    "होटल कहाँ है", "निकटतम होटल कहाँ है", "अस्पताल कहाँ है",
    "निकटतम अस्पताल कहाँ है", "रेस्तरां कहाँ है", "बाथरूम कहाँ है",

    # Personal information
    "मेरा नाम है", "मेरा नाम जॉन है", "मेरा नाम मैरी है", "मेरा नाम एलेक्स है",
    "मैं से हूँ", "मैं भारत से हूँ", "मैं अमेरिका से हूँ", "मैं लंदन से हूँ",

    # Common combinations
    "इसकी कीमत क्या है", "यह कितना है", "कीमत क्या है",
    "उसकी कीमत क्या है", "वह किताब कितनी है", "यह कलम कितनी है",
]

# -----------------
# Vocabulary
# -----------------
def build_vocab(sentences, is_english=True):
    vocab = {"<SOS>": SOS_token, "<EOS>": EOS_token, "<PAD>": PAD_token, "<UNK>": UNK_token}
    idx = 4

    word_freq = Counter()

    for sent in sentences:
        if is_english:
            words = re.findall(r'\b\w+\b', sent.lower())
            word_freq.update(words)
        else:
            words = sent.split()
            for word in words:
                if word not in vocab:
                    vocab[word] = idx
                    idx += 1

    if is_english:
        for word, freq in word_freq.items():
            if word not in vocab:
                vocab[word] = idx
                idx += 1

    return vocab

print("Building vocabularies...")
eng_vocab = build_vocab(english_sentences, is_english=True)
hin_vocab = build_vocab(hindi_sentences, is_english=False)

input_vocab_size = len(eng_vocab)
output_vocab_size = len(hin_vocab)

print(f"English vocabulary size: {input_vocab_size}")
print(f"Hindi vocabulary size: {output_vocab_size}")

# -----------------
# Tokenization
# -----------------
def tokenize_english(sent, vocab, max_len):
    words = re.findall(r'\b\w+\b', sent.lower())
    tokens = [SOS_token]

    for word in words:
        if word in vocab:
            tokens.append(vocab[word])
        else:
            tokens.append(UNK_token)

    tokens = tokens[:max_len-1] + [EOS_token]
    while len(tokens) < max_len:
        tokens.append(PAD_token)
    return tokens

def tokenize_hindi(sent, vocab, max_len):
    tokens = [SOS_token]
    words = sent.split()

    for word in words:
        if word in vocab:
            tokens.append(vocab[word])
        else:
            tokens.append(UNK_token)

    tokens = tokens[:max_len-1] + [EOS_token]
    while len(tokens) < max_len:
        tokens.append(PAD_token)
    return tokens

print("Tokenizing data...")
X_data = torch.tensor([tokenize_english(s, eng_vocab, max_input_len) for s in english_sentences]).to(device)
Y_data = torch.tensor([tokenize_hindi(s, hin_vocab, max_output_len) for s in hindi_sentences]).to(device)

inv_eng_vocab = {v: k for k, v in eng_vocab.items()}
inv_hin_vocab = {v: k for k, v in hin_vocab.items()}

print(f"Training data: {len(english_sentences)} sentences")

# -----------------
# Simple and Robust Model Architecture
# -----------------
class Encoder(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(input_size, embedding_dim, padding_idx=PAD_token)
        self.gru = nn.GRU(embedding_dim, hidden_size, num_layers=num_layers,
                         batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        outputs, hidden = self.gru(embedded)
        return outputs, hidden

class Attention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size * 2, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        batch_size = encoder_outputs.shape[0]
        seq_len = encoder_outputs.shape[1]

        hidden = hidden.unsqueeze(1).repeat(1, seq_len, 1)

        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        attention = self.v(energy).squeeze(2)

        attn_weights = F.softmax(attention, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)

        return context, attn_weights

class Decoder(nn.Module):
    def __init__(self, output_size, hidden_size, num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(output_size, embedding_dim, padding_idx=PAD_token)
        self.attention = Attention(hidden_size)
        self.gru = nn.GRU(embedding_dim + hidden_size, hidden_size, num_layers=num_layers,
                         batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc_out = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden, encoder_outputs):
        # x shape: (batch_size, 1)
        # hidden shape: (num_layers, batch_size, hidden_size)
        # encoder_outputs shape: (batch_size, seq_len, hidden_size)

        embedded = self.dropout(self.embedding(x))

        # Use the last layer hidden state for attention
        if hidden.dim() == 3:
            hidden_for_attention = hidden[-1]  # (batch_size, hidden_size)
        else:
            hidden_for_attention = hidden

        context, attn_weights = self.attention(hidden_for_attention, encoder_outputs)

        # Combine embedded input and context
        gru_input = torch.cat((embedded, context.unsqueeze(1)), dim=2)

        output, hidden = self.gru(gru_input, hidden)
        output = output.squeeze(1)

        prediction = self.fc_out(output)

        return prediction, hidden, attn_weights

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(device)
        encoder_outputs, hidden = self.encoder(src)

        input = trg[:, 0].unsqueeze(1)  # First token is SOS

        for t in range(1, trg_len):
            output, hidden, _ = self.decoder(input, hidden, encoder_outputs)
            outputs[:, t] = output

            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input = trg[:, t].unsqueeze(1) if teacher_force else top1.unsqueeze(1)

        return outputs

# -----------------
# Initialize Model
# -----------------
print("Initializing model...")
encoder = Encoder(input_vocab_size, hidden_size, num_layers=2, dropout=0.3).to(device)
decoder = Decoder(output_vocab_size, hidden_size, num_layers=2, dropout=0.3).to(device)
model = Seq2Seq(encoder, decoder).to(device)

# Test forward pass to verify dimensions
print("Testing model dimensions...")
with torch.no_grad():
    test_src = X_data[:1]  # Batch of 1
    test_trg = Y_data[:1]
    test_output = model(test_src, test_trg, teacher_forcing_ratio=1.0)
    print(f"Input shape: {test_src.shape}")
    print(f"Output shape: {test_output.shape}")
    print("✓ Model dimensions correct!")

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# -----------------
# Training
# -----------------
criterion = nn.CrossEntropyLoss(ignore_index=PAD_token)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

print("\nStarting training...")

best_loss = float('inf')
losses = []

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()

    # Dynamic teacher forcing
    tf_ratio = max(0.3, initial_teacher_forcing * (1 - epoch / (epochs * 0.8)))

    output = model(X_data, Y_data, tf_ratio)
    output_dim = output.shape[-1]

    loss = criterion(output[:, 1:].reshape(-1, output_dim), Y_data[:, 1:].reshape(-1))
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    losses.append(loss.item())

    if loss.item() < best_loss:
        best_loss = loss.item()
        torch.save({
            'encoder_state_dict': encoder.state_dict(),
            'decoder_state_dict': decoder.state_dict(),
            'eng_vocab': eng_vocab,
            'hin_vocab': hin_vocab,
            'config': {
                'embedding_dim': embedding_dim,
                'hidden_size': hidden_size,
            }
        }, 'best_model.pth')

    if epoch % 500 == 0:
        print(f"Epoch {epoch:4d} | Loss: {loss.item():.4f} | TF: {tf_ratio:.3f} | Best: {best_loss:.4f}")

print(f"Training completed! Best loss: {best_loss:.4f}")

# Load best model
checkpoint = torch.load('best_model.pth')
encoder.load_state_dict(checkpoint['encoder_state_dict'])
decoder.load_state_dict(checkpoint['decoder_state_dict'])

# -----------------
# Translation Function
# -----------------
def translate(sentence, max_length=25):
    model.eval()
    with torch.no_grad():
        tokens = tokenize_english(sentence, eng_vocab, max_input_len)
        X = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)

        encoder_outputs, hidden = encoder(X)

        input_token = torch.tensor([[SOS_token]], device=device)
        decoded_words = []

        for _ in range(max_length):
            output, hidden, _ = decoder(input_token, hidden, encoder_outputs)
            top1 = output.argmax(1)

            if top1.item() == EOS_token:
                break

            if top1.item() in inv_hin_vocab:
                decoded_words.append(inv_hin_vocab[top1.item()])
            else:
                decoded_words.append('?')

            input_token = top1.unsqueeze(1)

        return ' '.join(decoded_words)

# -----------------
# Testing
# -----------------
print("\n" + "="*80)
print("TRANSLATION RESULTS")
print("="*80)

print("\n📝 Training Sentences:")
test_examples = [
    "hello",
    "good morning",
    "how are you",
    "thank you",
    "what is your name",
    "where is the hotel",
    "my name is john",
    "i need help",
]

for sent in test_examples:
    translated = translate(sent)
    print(f"EN: {sent:25} -> HI: {translated}")

print("\n🌟 Custom Sentences:")
custom_sentences = [
    "hello my friend",
    "how are you doing today",
    "thank you very much",
    "good morning everyone",
    "what is your age",
    "i need water and food",
    "where is the nearest hospital",
    "my name is alex",
]

for sent in custom_sentences:
    translated = translate(sent)
    print(f"EN: {sent:35} -> HI: {translated}")

# -----------------
# Interactive Function
# -----------------
def translate_interactive(sentence):
    """Simple translation function for interactive use"""
    return translate(sentence)

print("\n" + "="*80)
print("MODEL READY FOR USE!")
print("="*80)
print("Usage: translate_interactive('your english sentence here')")
print("\nExamples:")
print(f"  'hello' -> {translate_interactive('hello')}")
print(f"  'how are you' -> {translate_interactive('how are you')}")
print(f"  'thank you very much' -> {translate_interactive('thank you very much')}")

# Test a few more examples
print("\n" + "="*80)
print("ADDITIONAL TESTING")
print("="*80)

additional_tests = [
    "good night",
    "see you later",
    "please help me",
    "where is the bathroom",
    "how much does this cost",
    "i am from india",
]

for test in additional_tests:
    result = translate_interactive(test)
    print(f"EN: {test:30} -> HI: {result}")

print("\n🎯 Training completed successfully!")
print(f"📊 Final loss: {best_loss:.4f}")
print(f"🔧 Model saved as 'best_model.pth'")
