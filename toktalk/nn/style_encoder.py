import torch
import torch.nn as nn


class StyleEncoder(nn.Module):
    def __init__(self, in_channels=104, out_channels=80, hidden_dim=256, num_heads=8, num_layers=4, dropout=0.1, act_fn='gelu'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim

        # Input projection
        self.input_proj = nn.Linear(in_channels, hidden_dim)

        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, 200, hidden_dim) * 0.02)

        # Self-attention layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation=act_fn,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, self.out_channels)

    def forward(self, x, mask=None):
        """
        x: (B, T, in_channels)
        mask: (B, 1, T) with 1 for valid tokens and 0 for padding
        """
        B, T, _ = x.shape
        x = self.input_proj(x)

        if T <= self.pos_encoding.size(1):
            x = x + self.pos_encoding[:, :T, :]
        else:
            raise ValueError(f"Input sequence length {T} exceeds maximum supported length {self.pos_encoding.size(1)}.")

        if mask is not None:
            attn_mask = (mask.squeeze(1) == 0)
        else:
            attn_mask = None

        x = self.transformer(x, src_key_padding_mask=attn_mask)
        x = self.output_proj(x)
        return x

class StyleDecoder(nn.Module):
    def __init__(self, in_channels=80, out_channels=112, hidden_dim=256, num_layers=3, dropout=0.1, act_fn='gelu'):
        super().__init__()
        acts = {
            'relu': nn.ReLU,
            'gelu': nn.GELU,
            'silu': nn.SiLU,
            'leaky_relu': nn.LeakyReLU,
        }
        if act_fn.lower() not in acts:
            raise ValueError(f"Unsupported activation: {act_fn}")
        layers = []
        cur_dim = in_channels
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(cur_dim, hidden_dim),
                acts[act_fn.lower()](),
                nn.Dropout(p=dropout),
            ])
            cur_dim = hidden_dim
        layers.append(nn.Linear(cur_dim, out_channels))
        self.backbone = nn.Sequential(*layers)

        # initialize the output layer to produce small values
        nn.init.xavier_uniform_(self.backbone[-1].weight, gain=0.01)
        nn.init.zeros_(self.backbone[-1].bias)



    def forward(self, x):
        # x: (B, in_channels)
        # out: (B, out_channels)
        x = self.backbone(x)
        return x



class EmotionAttn(nn.Module):
    def __init__(self, in_channels=80, hidden_dim=256, num_heads=8, num_layers=4, num_classes=8, dropout=0.1, act_fn='gelu'):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # Input projection
        self.input_proj = nn.Linear(in_channels, hidden_dim)

        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, 200, hidden_dim) * 0.02)

        # Self-attention layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation=act_fn,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, mask=None):
        B, T, _ = x.shape

        # Input projection: (B, T, 80) -> (B, T, hidden_dim)
        x = self.input_proj(x)

        # Add positional encoding
        if T <= self.pos_encoding.size(1):
            x = x + self.pos_encoding[:, :T, :]
        else:
            raise ValueError(f"Input sequence length {T} exceeds maximum supported length {self.pos_encoding.size(1)}.")
            # # Handle sequences longer than pre-computed positional encoding
            # pos_enc = self.pos_encoding.repeat(1, (T // self.pos_encoding.size(1)) + 1, 1)
            # x = x + pos_enc[:, :T, :]

        # Create attention mask from padding mask
        # mask: (B, 1, T) -> (B, T)
        if mask is not None:
            attn_mask = mask.squeeze(1)  # (B, T)
            # Convert to boolean mask (True for padding tokens)
            attn_mask = (attn_mask == 0)
        else:
            attn_mask = None

        # Self-attention: (B, T, hidden_dim)
        x = self.transformer(x, src_key_padding_mask=attn_mask)

        # Output projection: (B, T, hidden_dim) -> (B, T, num_classes)
        x = self.output_proj(x)
        return x

class EmotionMLP(nn.Module):
    def __init__(self, in_channels=80, hidden_dim=256, num_layers=2, num_classes=8, dropout=0.1, act_fn='gelu'):
        super().__init__()
        acts = {
            'relu': nn.ReLU,
            'gelu': nn.GELU,
            'silu': nn.SiLU,
            'leaky_relu': nn.LeakyReLU,
        }
        if act_fn.lower() not in acts:
            raise ValueError(f"Unsupported activation: {act_fn}")
        layers = []
        cur_dim = in_channels
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(cur_dim, hidden_dim),
                acts[act_fn.lower()](),
                nn.Dropout(p=dropout),
            ])
            cur_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(cur_dim, num_classes)
        # self.prob = nn.Sigmoid()

    def forward(self, x, mask=None):
        batch, steps, feats = x.shape
        x = x.reshape(batch * steps, feats)
        x = self.backbone(x)
        x = self.classifier(x)
        # x = self.prob(x)
        return x.reshape(batch, steps, -1)
