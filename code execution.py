

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import time
from itertools import chain


paragraph = [
    "Machine memory evolves over time.",
    "Operator-theoretic memory is powerful.",
    "Each token updates the internal state.",
    "Selective remembering is essential.",
    "The state itself performs reasoning.",
    "Forget irrelevant details automatically.",
    "Always-on systems read streaming input.",
    "Memory becomes computation itself.",
    "Long sequences can be handled efficiently.",
    "This is a demonstration of the concept."
]



vocab = list(set(chain.from_iterable([line.split() for line in paragraph])))
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for w, i in word2idx.items()}

def tokenize(sentence):
    return torch.tensor([word2idx[w] for w in sentence.split()], dtype=torch.long)

tokenized_paragraph = [tokenize(line) for line in paragraph]



class OperatorMemory(nn.Module):
    def __init__(self, vocab_size, embed_dim, state_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.K = nn.Linear(state_dim, state_dim)
        self.B = nn.Linear(embed_dim, state_dim)
        self.activation = nn.Tanh()

    def forward(self, x_state, input_tokens):
        u = self.embedding(input_tokens).mean(dim=0)
        return self.activation(self.K(x_state) + self.B(u))


class SimpleRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)

    def forward(self, tokens, h):
        emb = self.embedding(tokens).unsqueeze(0)
        out, h_next = self.rnn(emb, h)
        return out.squeeze(0), h_next


class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, nhead=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos = nn.Parameter(torch.zeros(1, 300, embed_dim))
        layer = nn.TransformerEncoderLayer(embed_dim, nhead)
        self.encoder = nn.TransformerEncoder(layer, 1)

    def forward(self, tokens):
        emb = self.embedding(tokens).unsqueeze(1) + self.pos[:, :len(tokens), :]
        return self.encoder(emb).squeeze(1)


class Readout(nn.Module):
    def __init__(self, state_dim, vocab_size):
        super().__init__()
        self.linear = nn.Linear(state_dim, vocab_size)

    def forward(self, x):
        return self.linear(x)



embed_dim = 16
state_dim = 32
vocab_size = len(vocab)

operator_memory = OperatorMemory(vocab_size, embed_dim, state_dim)
rnn_model = SimpleRNN(vocab_size, embed_dim, state_dim)
transformer_model = SimpleTransformer(vocab_size, embed_dim)
readout = Readout(state_dim, vocab_size)



x_state = torch.zeros(state_dim)
h_rnn = torch.zeros(1, 1, state_dim)

operator_states = []

print("\n--- Memory State Norms ---")
for i, tokens in enumerate(tokenized_paragraph):
    x_state = operator_memory(x_state, tokens)
    operator_states.append(x_state.detach())
    rnn_out, h_rnn = rnn_model(tokens, h_rnn)
    tf_out = transformer_model(tokens)

    print(
        f"Line {i+1}: "
        f"Operator={x_state.norm():.4f}, "
        f"RNN={rnn_out.mean(0).norm():.4f}, "
        f"Transformer={tf_out.mean(0).norm():.4f}"
    )


logits = readout(x_state)
top_words = [idx2word[i.item()] for i in logits.topk(5).indices]
print("\nTop predicted words from Operator Memory:", top_words)



long_paragraph = paragraph * 5
tokenized_long = [tokenize(line) for line in long_paragraph]

optimizer = torch.optim.Adam(
    list(operator_memory.parameters()) + list(readout.parameters()), lr=0.01
)
criterion = nn.CrossEntropyLoss()

for epoch in range(5):
    x_state = torch.zeros(state_dim)
    loss_sum = 0
    for line in tokenized_long:
        for i in range(len(line) - 1):
            x_state = operator_memory(x_state, line[i].unsqueeze(0)).detach()
            loss = criterion(readout(x_state).unsqueeze(0), line[i+1].unsqueeze(0))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
    print(f"Epoch {epoch+1} Loss: {loss_sum/len(tokenized_long):.4f}")



x_state = torch.zeros(state_dim)
norms = []
for line in tokenized_long:
    for tok in line:
        x_state = operator_memory(x_state, tok.unsqueeze(0))
        norms.append(x_state.norm().item())

plt.plot(norms)
plt.title("Operator Memory Energy Stability")
plt.xlabel("Token Index")
plt.ylabel("State Norm")
plt.show()

print("Selective Forgetting Metric:", norms[0] - norms[-1])



lengths = [10, 50, 100, 200]
op_times, tf_times = [], []

for L in lengths:
    seq = torch.randint(0, vocab_size, (L,))
    x = torch.zeros(state_dim)

    start = time.time()
    for tok in seq:
        x = operator_memory(x, tok.unsqueeze(0))
    op_times.append(time.time() - start)

    start = time.time()
    transformer_model(seq)
    tf_times.append(time.time() - start)

print("\nSequence Lengths:", lengths)
print("Operator Times:", op_times)
print("Transformer Times:", tf_times)


