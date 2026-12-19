"""SherlockGPT | Ders 1-9: Tokenization -> Bigram -> Self-Attention -> Öğrenilebilir Q/K/V

Bu dosya, birlikte işlediğimiz örnekleri ders sırasına göre bir araya getirir.
Kodlar eğitim amaçlıdır; henüz tam bir Transformer modeli kurulmamıştır.

Kurulum:
    pip install torch

Çalıştırma:
    python ders.py
    python ders.py --text sherlock.txt
    python ders.py --text sherlock.txt --steps 1000

Not: Gerçek Sherlock metnini kullanmak için Project Gutenberg'deki
'The Adventures of Sherlock Holmes' kitabının plain-text sürümünü
'sherlock.txt' adıyla aynı klasöre kaydet. Dosya yoksa küçük bir
öğretici örnek metin kullanılır (kitap üzerinde eğitim sayılmaz).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def heading(name: str) -> None:
    print(f"\n{'=' * 16} {name} {'=' * 16}")


def build_tokenizer(text: str):
    """Ders 1: Character-level vocabulary ve encode/decode."""
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}

    def encode(s: str) -> list[int]:
        return [stoi[c] for c in s]

    def decode(ids) -> str:
        return "".join(itos[int(i)] for i in ids)

    return chars, stoi, itos, encode, decode


def lesson_1_tokenizer() -> None:
    heading('Ders 1 | Tokenizer')
    text = 'Sherlock Holmes'
    chars, stoi, itos, encode, decode = build_tokenizer(text)
    print('Metin:', text)
    print('Vocabulary:', chars)
    print('Vocabulary size:', len(chars))
    print('stoi:', stoi)
    print('itos:', itos)
    print('encode("Holmes"):', encode('Holmes'))
    print('decode:', decode(encode('Holmes')))
    # encode('Watson') -> KeyError: Karakterler sözlükte yok.


def lesson_2_inputs_targets() -> None:
    heading('Ders 2 | Input, target, context')
    text = 'SHERLOCK'
    _, stoi, _, _, decode = build_tokenizer(text)
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    block_size = 4
    x = data[:block_size]
    y = data[1:block_size + 1]
    print('Input:', x, '=>', decode(x))
    print('Target:', y, '=>', decode(y))
    for t in range(block_size):
        print('Bağlam:', decode(x[:t + 1]), '| Sonraki:', decode(y[t:t + 1]))


def lesson_3_softmax_and_loss() -> None:
    heading('Ders 3 | Logits, softmax, loss')
    logits = torch.tensor([2.0, 1.0, 0.0])
    probs = F.softmax(logits, dim=0)
    print('Logits:', logits)
    print('Olasılıklar:', probs)
    print('Olasılık toplamı:', probs.sum().item())
    # Cross entropy için shape [batch_size, num_classes] olmalı.
    target = torch.tensor([0])
    loss = F.cross_entropy(logits.unsqueeze(0), target)
    print('Doğru L için loss:', loss.item())


def lesson_4_gradients() -> None:
    heading('Ders 4 | Backpropagation, gradient')
    logits = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
    target = torch.tensor([0])
    loss = F.cross_entropy(logits, target)
    loss.backward()  # Gradient hesaplar; ağırlıkları kendiliğinden güncellemez.
    print('Logits shape:', logits.shape)
    print('Target shape:', target.shape)
    print('Loss:', loss.item())
    print('Gradient:', logits.grad)
    print('Softmax - one_hot:', F.softmax(logits.detach(), -1) - F.one_hot(target, 3))


def lesson_5_optimizer() -> None:
    heading('Ders 5 | Öğrenilebilir ağırlık ve optimizer')
    torch.manual_seed(42)
    x = torch.tensor([[1.0]])
    target = torch.tensor([0])
    model = nn.Linear(1, 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    before = model.weight.detach().clone()
    print('Önce ağırlık:', before)

    for step in range(10):
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, target)
        loss.backward()
        if step == 0:
            print('İlk weight gradient:', model.weight.grad)
        optimizer.step()
        print(f'Step {step + 1:2d}: loss={loss.item():.4f}')

    print('Sonra ağırlık:', model.weight.detach())
    print('Ağırlık farkı:', model.weight.detach() - before)
    print('Güncellemeden sonraki loss:', F.cross_entropy(model(x), target).item())

    print('\nLearning-rate karşılaştırması (aynı başlangıç):')
    for lr in [0.001, 0.1, 1.0]:
        torch.manual_seed(42)
        test_model = nn.Linear(1, 3)
        opt = torch.optim.SGD(test_model.parameters(), lr=lr)
        losses = []
        for _ in range(10):
            opt.zero_grad()
            current_loss = F.cross_entropy(test_model(x), target)
            current_loss.backward()
            opt.step()
            losses.append(current_loss.item())
        post_step_loss = F.cross_entropy(test_model(x), target).item()
        print(f'lr={lr:<5} | ilk={losses[0]:.4f} | 10. adım öncesi={losses[-1]:.4f} | sonrası={post_step_loss:.4f}')


def read_book(path: Path | None) -> tuple[str, bool]:
    """Kitap varsa kullan; yoksa yalnızca kodu deneyebilmek için demo metni."""
    if path is None or not path.is_file():
        print('\nUYARI: sherlock.txt bulunamadı. Eğitim kitap yerine ÖRNEK metinle yapılacak.')
        sample = (
            'Sherlock Holmes looked at Watson. The detective opened the door. '
            'Watson wondered what Holmes would discover next. '
            'The mystery began in Baker Street.\n'
        )
        return sample * 300, False

    text = path.read_text(encoding='utf-8-sig')
    # Gutenberg başlık/son bilgisi varsa kaldır. Sürüme göre marker'lar değişebilir.
    start_tag = '*** START OF THE PROJECT GUTENBERG EBOOK'
    end_tag = '*** END OF THE PROJECT GUTENBERG EBOOK'
    start = text.find(start_tag)
    if start >= 0:
        text = text[text.find('\n', start) + 1:]
    end = text.find(end_tag)
    if end >= 0:
        text = text[:end]
    return text.strip(), True


class BigramLanguageModel(nn.Module):
    """Ders 6: Her token için doğrudan bir sonraki token logit'leri."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        logits = self.token_embedding_table(idx)  # [B, T, V]
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.reshape(B * T, C), targets.reshape(B * T))
        return logits, loss


@torch.no_grad()
def generate_bigram(model: nn.Module, start_id: int, decode, max_new_tokens: int = 200) -> str:
    model.eval()
    idx = torch.tensor([[start_id]], dtype=torch.long)
    for _ in range(max_new_tokens):
        logits, _ = model(idx)
        last_logits = logits[:, -1, :]
        probs = F.softmax(last_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return decode(idx[0].tolist())


def lesson_6_bigram(path: Path | None, steps: int):
    heading('Ders 6 | Sherlock Bigram eğitimi')
    text, is_book = read_book(path)
    chars, stoi, itos, encode, decode = build_tokenizer(text)
    vocab_size = len(chars)
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    batch_size, block_size = 16, 8
    if len(val_data) <= block_size:
        raise ValueError('Validation bölümü block_size için çok kısa.')

    def get_batch(split: str):
        source = train_data if split == 'train' else val_data
        ix = torch.randint(0, len(source) - block_size, (batch_size,))
        x = torch.stack([source[i:i + block_size] for i in ix])
        y = torch.stack([source[i + 1:i + block_size + 1] for i in ix])
        return x, y

    print('Veri kaynağı:', 'Sherlock kitabı' if is_book else 'ÖRNEK METİN')
    print('Karakter sayısı:', len(text), '| vocabulary:', vocab_size)
    print('Train:', train_data.shape, '| Validation:', val_data.shape)
    xb, yb = get_batch('train')
    print('Örnek input:', repr(decode(xb[0].tolist())))
    print('Örnek target:', repr(decode(yb[0].tolist())))

    torch.manual_seed(42)
    model = BigramLanguageModel(vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(steps):
        model.train()
        xb, yb = get_batch('train')
        logits, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % max(1, steps // 5) == 0 or step == steps - 1:
            print(f'Step {step:4d} | train batch loss: {loss.item():.4f}')

    model.eval()
    with torch.no_grad():
        # Tek batch sonucu dalgalanabilir; birden fazla batch'in ortalamasını alıyoruz.
        losses = [model(*get_batch('val'))[1].item() for _ in range(10)]
    print('Validation loss (10 batch ortalaması):', sum(losses) / len(losses))

    start_id = stoi.get('S', 0)
    print('\nÜretilen metin:\n', generate_bigram(model, start_id, decode))
    # data'ı da döndürüyoruz: Ders 9 aynı token dizisini kullanacak.
    return model, encode, decode, vocab_size, stoi, data


def lesson_7_embeddings(bigram_model, encode, vocab_size):
    heading('Ders 7 | Embedding ve bağlam')
    torch.manual_seed(42)
    token_embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=4)
    for example in ['the', 'she', 'eht']:
        try:
            x = torch.tensor([encode(example)])
        except KeyError:
            print(f'{example!r} sözlükte olmayan karakter içerdiği için atlandı.')
            return
        print(example, '| idx shape:', tuple(x.shape), '| embedding shape:', tuple(token_embedding(x).shape))

    x1 = torch.tensor([encode('the')])
    x2 = torch.tensor([encode('she')])
    emb1, emb2 = token_embedding(x1), token_embedding(x2)
    print('Son e embeddingleri aynı mı?', torch.allclose(emb1[0, -1], emb2[0, -1]))
    print('Ortalama context aynı mı?', torch.allclose(emb1.mean(dim=1), emb2.mean(dim=1)))
    print('Bigram çıktısı aynı mı?', torch.allclose(bigram_model(x1)[0][0, -1], bigram_model(x2)[0][0, -1]))
    x3 = torch.tensor([encode('eht')])
    print('the ve eht ortalamaları aynı mı?', torch.allclose(emb1.mean(dim=1), token_embedding(x3).mean(dim=1)))


def lesson_8_attention() -> None:
    heading('Ders 8 | Causal scaled dot-product attention')
    # Q, K, V bu derste sabittir; henüz öğrenilebilir nn.Linear yok.
    Q = torch.tensor([[1., 0.], [0., 1.], [1., 2.]])
    K = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    V = torch.tensor([[1., 0.], [0., 2.], [2., 1.]])
    scores = Q @ K.T
    d_k = K.shape[-1]
    scores = scores / math.sqrt(d_k)
    T = scores.shape[0]
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    scores = scores.masked_fill(~mask, float('-inf'))
    weights = F.softmax(scores, dim=-1)
    output = weights @ V
    print('Q:', Q.shape, '| K:', K.shape, '| V:', V.shape)
    print('Causal attention mask:\n', mask)
    print('Attention weights:\n', weights)
    print('Output:\n', output)
    print('Output shape:', output.shape)


class CausalSelfAttention(nn.Module):
    """Ders 9: Q, K ve V artık öğrenilebilir doğrusal dönüşümlerle (nn.Linear) üretilir.

    Ders 8'de Q, K, V sabit tensor'lardı. Burada üç nn.Linear ağırlığı eğitimde güncellenir.
    Tek head kullanıyoruz; head sayısı ve positional encoding bir sonraki ders.
    """

    def __init__(self, n_embed: int, head_size: int, block_size: int):
        super().__init__()
        # bias=False: kaydırmayı attention head yerine sonraki nn.Linear halletsin.
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        # Buffer eğitilmez ama modelle birlikte taşınır; causal maske sabittir.
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape
        k = self.key(x)    # [B, T, head_size]
        q = self.query(x)  # [B, T, head_size]
        v = self.value(x)  # [B, T, head_size]

        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])  # [B, T, T]
        # tril == 0 olan yerler gelecekteki tokenlar; -inf ile softmax'ta sıfırlanır.
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)  # [B, T, T]
        return weights @ v, weights  # out: [B, T, head_size]


class AttentionLanguageModel(nn.Module):
    """Ders 9: embedding -> causal self-attention (tek head) -> karakter logit'leri."""

    def __init__(self, vocab_size: int, n_embed: int = 4, head_size: int = 4, block_size: int = 8):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.attention = CausalSelfAttention(n_embed, head_size, block_size)
        self.lm_head = nn.Linear(head_size, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.token_embedding_table(idx)  # [B, T, n_embed]
        x, _ = self.attention(x)             # [B, T, head_size]
        logits = self.lm_head(x)             # [B, T, vocab_size]
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.reshape(B * T, C), targets.reshape(B * T))
        return logits, loss


def lesson_9_learnable_qkv(
    data: torch.Tensor, encode, decode, vocab_size: int, steps: int
) -> None:
    heading('Ders 9 | Öğrenilebilir Q/K/V ile Causal Self-Attention')
    torch.manual_seed(42)
    n_embed, head_size, block_size, batch_size = 4, 4, 8, 16

    attention = CausalSelfAttention(n_embed=n_embed, head_size=head_size, block_size=block_size)
    print('Öğrenilebilir parametreler:', [name for name, _ in attention.named_parameters()])
    print('Maske buffer (öğrenilemez):', tuple(dict(attention.named_buffers())['tril'].shape))

    # 1) Shape'lar: X -> Q, K, V
    x = torch.randn(1, 3, n_embed)  # 1 örnek, 3 token, her token n_embed boyutlu
    q, k, v = attention.query(x), attention.key(x), attention.value(x)
    print('X shape:', tuple(x.shape), '| Q shape:', tuple(q.shape), '| K shape:', tuple(k.shape))
    out, weights = attention(x)
    print('Scores/weights shape:', tuple(weights.shape), '| Output shape:', tuple(out.shape))
    print('Attention weights (satır = query, sütun = key):\n', weights[0])
    ones = torch.ones_like(weights.sum(-1))
    print('Her satırın toplamı 1 mi?', torch.allclose(weights.sum(-1), ones))
    print('Gelecek maskelendi mi?', bool((weights[0].triu(diagonal=1) == 0).all()))

    # 2) Eğitim: Q/K/V gerçekten güncelleniyor mu?
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    def get_batch(source: torch.Tensor):
        ix = torch.randint(0, len(source) - block_size, (batch_size,))
        xb = torch.stack([source[i:i + block_size] for i in ix])
        yb = torch.stack([source[i + 1:i + block_size + 1] for i in ix])
        return xb, yb

    model = AttentionLanguageModel(vocab_size, n_embed, head_size, block_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for step in range(steps):
        model.train()
        xb, yb = get_batch(train_data)
        _, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        if step == 0:
            print('Q ağırlığının gradienti var mı?', model.attention.query.weight.grad is not None)
        optimizer.step()
        if step % max(1, steps // 5) == 0 or step == steps - 1:
            print(f'Step {step:4d} | train batch loss: {loss.item():.4f}')

    model.eval()
    with torch.no_grad():
        losses = [model(*get_batch(val_data))[1].item() for _ in range(10)]
    print('Validation loss (10 batch ortalaması):', sum(losses) / len(losses))

    # 3) Bağlam farkı: 'the' ve 'she' aynı son karaktere sahip, 'hte' ise aynı karakterlerin sıralmışı.
    with torch.no_grad():
        try:
            words = {w: model.attention(model.token_embedding_table(torch.tensor([encode(w)])))[0]
                     for w in ('the', 'she', 'hte')}
        except KeyError:
            print("'the'/'she'/'hte' karakterleri sözlükte yok; karşılaştırma atlandı.")
            return
        emb = model.token_embedding_table(torch.tensor([encode('the')]))
        emb_she = model.token_embedding_table(torch.tensor([encode('she')]))
        print('Sadece embedding: the/she son karakter aynı mı?',
              torch.allclose(emb[0, -1], emb_she[0, -1]))
        print('Attention sonrası the/she farklandı mı?',
              not torch.allclose(words['the'][0, -1], words['she'][0, -1]))
        print('Ama the/hte hâlâ aynı mı (sıra bilgisi yok)?',
              torch.allclose(words['the'][0, -1], words['hte'][0, -1], atol=1e-6))
        print('Çıkarım: attention bağlamı toplar; sıra bilgisi için positional encoding gerekir.')


def main():
    parser = argparse.ArgumentParser(description='SherlockGPT Ders 1-9')
    parser.add_argument('--text', type=Path, default=Path('sherlock.txt'), help='Sherlock kitabı .txt yolu')
    parser.add_argument('--steps', type=int, default=1000, help='Bigram eğitim adımı (varsayılan: 1000)')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps en az 1 olmalı')

    lesson_1_tokenizer()
    lesson_2_inputs_targets()
    lesson_3_softmax_and_loss()
    lesson_4_gradients()
    lesson_5_optimizer()
    model, encode, decode, vocab_size, stoi, data = lesson_6_bigram(args.text, args.steps)
    lesson_7_embeddings(model, encode, vocab_size)
    lesson_8_attention()
    lesson_9_learnable_qkv(data, encode, decode, vocab_size, args.steps)
    print('\nBitti. Sıradaki ders: birden fazla head (multi-head attention) ve positional encoding.')


if __name__ == '__main__':
    main()
