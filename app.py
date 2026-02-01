from flask import Flask, render_template, request
import torch
import torch.nn as nn
import torchtext.data.utils
import pickle
import os

app = Flask(__name__)

# Device & Model Class
device = torch.device('cpu')  # change to 'cuda' if available

class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, num_layers, dropout_rate):
        super().__init__()
        self.num_layers = num_layers
        self.hid_dim    = hid_dim
        self.emb_dim    = emb_dim
        
        self.embedding  = nn.Embedding(vocab_size, emb_dim)
        self.lstm       = nn.LSTM(emb_dim, hid_dim, num_layers=num_layers,
                                  dropout=dropout_rate, batch_first=True)
        self.dropout    = nn.Dropout(dropout_rate)
        self.fc         = nn.Linear(hid_dim, vocab_size)

    def forward(self, src, hidden):
        embedding = self.dropout(self.embedding(src))
        output, hidden = self.lstm(embedding, hidden)
        output = self.dropout(output)
        prediction = self.fc(output)
        return prediction, hidden

    def init_hidden(self, batch_size, device):
        hidden = torch.zeros(self.num_layers, batch_size, self.hid_dim).to(device)
        cell   = torch.zeros(self.num_layers, batch_size, self.hid_dim).to(device)
        return hidden, cell

# Load tokenizer, vocab, and model
tokenizer = torchtext.data.utils.get_tokenizer('basic_english')

# Load vocab
vocab_path = 'vocab.pkl'
if os.path.exists(vocab_path):
    with open(vocab_path, 'rb') as f:
        vocab = pickle.load(f)
    itos = vocab.get_itos()
    stoi = vocab.get_stoi()
    VOCAB_SIZE = len(vocab)
    print(f"Vocab loaded: {VOCAB_SIZE} tokens")
else:
    raise FileNotFoundError(f"vocab.pkl not found in {os.getcwd()}")

# Load model
model_path = 'best-val-lstm_lm_folktales.pt'
model = LSTMLanguageModel(
    vocab_size=VOCAB_SIZE,
    emb_dim=512,
    hid_dim=512,
    num_layers=2,
    dropout_rate=0.3
).to(device)

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print("Model loaded successfully.")

# Generation function
def generate(prompt, max_seq_len=150, temperature=0.9, top_k=40, min_length=30):
    if not prompt.strip():
        return "Please enter a prompt."

    tokens = tokenizer(prompt)
    indices = [stoi.get(t, stoi['<unk>']) for t in tokens]
    len_prompt = len(indices)

    hidden = model.init_hidden(1, device)

    # Warm-up hidden state with the prompt
    with torch.no_grad():
        for token_id in indices:
            src = torch.LongTensor([[token_id]]).to(device)
            _, hidden = model(src, hidden)

    last_idx = indices[-1]

    for _ in range(max_seq_len):
        src = torch.LongTensor([[last_idx]]).to(device)
        prediction, hidden = model(src, hidden)

        probs = torch.softmax(prediction[0, -1] / temperature, dim=-1)

        # Repetition penalty (reduce probability of recent tokens)
        penalty = 1.15
        for recent in indices[-6:]:
            if recent < len(probs):
                probs[recent] /= penalty

        probs = probs / probs.sum()  # renormalize

        # Top-k sampling
        top_k_probs, top_k_idx = torch.topk(probs, top_k)
        top_k_probs = top_k_probs / top_k_probs.sum()

        # Sample next token, retry if <unk>
        retry = 0
        while True:
            next_idx = torch.multinomial(top_k_probs, num_samples=1).item()
            token_id = top_k_idx[next_idx].item()
            if token_id != stoi['<unk>'] or retry >= 5:
                break
            retry += 1

        # Force longer output before allowing <eos>
        if token_id == stoi['<eos>'] and (len(indices) - len_prompt) < min_length:
            continue

        indices.append(token_id)
        last_idx = token_id

        if token_id == stoi['<eos>']:
            break

    # Convert indices to words
    generated = ' '.join(itos[i] for i in indices)

    # Clean spacing and punctuation
    generated = generated.replace(' ,', ',').replace(' .', '.')
    generated = generated.replace(' !', '!').replace(' ?', '?')
    generated = generated.replace('  ', ' ').strip()

    # Capitalize first letter
    if generated:
        generated = generated[0].upper() + generated[1:]

    return generated

# Flask routes
@app.route('/', methods=['GET', 'POST'])
def index():
    generated_text = ""
    prompt = ""

    if request.method == 'POST':
        prompt = request.form.get('prompt', '').strip()
        if prompt:
            generated_text = generate(
                prompt,
                max_seq_len=200,   # longer story
                temperature=0.9,
                top_k=40,
                min_length=50      # ensures longer sentences
            )

    return render_template('index.html', prompt=prompt, generated_text=generated_text)

if __name__ == '__main__':
    print(f"Current directory: {os.getcwd()}")
    app.run(debug=True)