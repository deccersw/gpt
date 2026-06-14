import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

n_embed = 512
n_heads = 8
block_size = 8
batch_size = 8
vocab_size = 10000
min_frequency = 2
n_layers = 8
learning_rate = 1e-3
max_iters = 2000
eval_iters = 200


path_to_corpus = "input.txt"
path_to_tokenizer = "tokenizer.json"


device = 'mps' if torch.backends.mps.is_available() else 'cpu'

torch.manual_seed(42)


def get_batch(data: torch.Tensor, block_size: int, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size + 1] for i in ix])
    return x, y


class Head(nn.Module):
    def __init__(self, n_embed):
        super().__init__()
        self.q = nn.Linear(in_features=n_embed,
                           out_features=n_embed // n_heads, bias=False)
        self.k = nn.Linear(in_features=n_embed,
                           out_features=n_embed // n_heads, bias=False)
        self.v = nn.Linear(in_features=n_embed,
                           out_features=n_embed // n_heads, bias=False)
        self.register_buffer('tril', torch.tril(
            torch.ones((block_size, block_size))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        query = self.q(x)
        key = self.k(x)
        value = self.v(x)

        d_k = n_embed // n_heads

        score = query @ key.transpose(-2, -1) / (d_k ** 0.5)
        score = score.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        score = torch.softmax(score, dim=-1) @ value
        return score


class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads: int, n_embed: int):
        super().__init__()
        self.mha = nn.ModuleList([Head(n_embed) for _ in range(n_heads)])
        self.proj = nn.Linear(n_embed, n_embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.mha], dim=-1)
        return self.proj(out)


class FeedForward(nn.Module):
    def __init__(self, n_embed: int):
        super().__init__()
        self.ffv = nn.Sequential(
            nn.Linear(in_features=n_embed,
                      out_features=4 * n_embed),
            nn.GELU(),
            nn.Linear(in_features=4 * n_embed, out_features=n_embed),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffv(x)


class TransformerBlock(nn.Module):
    def __init__(self, n_embed: int, n_heads: int):
        super().__init__()
        self.mha = MultiHeadAttention(n_heads=n_heads, n_embed=n_embed)
        self.ffv = FeedForward(n_embed)
        self.rmsn1 = nn.RMSNorm(n_embed)
        self.rmsn2 = nn.RMSNorm(n_embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mha(self.rmsn1(x)) + x
        x = self.ffv(self.rmsn2(x)) + x
        return x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embed)
        self.pos_emb = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(
            *[TransformerBlock(n_embed=n_embed, n_heads=n_heads) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(n_embed)
        self.head = nn.Linear(n_embed, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.token_emb(idx) + self.pos_emb(torch.arange(T, device=device))
        x = self.blocks(x)
        x = self.norm(x)
        logits = self.head(x)
        return logits


@torch.no_grad()
def estimate_loss(model, data):
    model.eval()
    losses = torch.zeros(eval_iters)
    for i in range(eval_iters):
        x, targets = get_batch(data, block_size, batch_size)
        logits = model(x)
        B, T, C = logits.shape
        losses[i] = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
    model.train()
    return losses.mean()


class BPETokenizer():
    def __init__(self, path_to_tokenizer):
        self.trainer = BpeTrainer(special_tokens=["[UNK]", "[BOS]", "[EOS]", "[PAD]"],
                                  vocab_size=vocab_size,
                                  min_frequency=min_frequency)
        self.path_to_tokenizer = path_to_tokenizer

    def train(self, path_to_corpus: str) -> None:
        tokenizer = Tokenizer(BPE())
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.train([path_to_corpus], trainer=self.trainer)
        tokenizer.save(self.path_to_tokenizer, pretty=True)
        self.tokenizer = tokenizer

    def encode(self, text: str) -> torch.Tensor:
        output = self.tokenizer.encode(text)
        return torch.tensor(output.ids, dtype=torch.long, device=device)


model = Model().to(device)

tokenizer = BPETokenizer(path_to_tokenizer)
tokenizer.train(path_to_corpus)

with open(path_to_corpus, "r") as f:
    data = f.read()
    tokens = tokenizer.encode(data)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

n = int(0.9 * len(tokens))
train_data = tokens[:n]
val_data = tokens[n:]

for step in range(max_iters):
    x, targets = get_batch(train_data, block_size, batch_size)

    logits = model(x)
    B, T, C = logits.shape

    loss = F.cross_entropy(logits.view(B*T, C),
                           targets.view(B*T))

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    if step % 200 == 0:
        train_loss = estimate_loss(model, train_data)
        val_loss = estimate_loss(model, val_data)
        print(
            f"step {step} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")
