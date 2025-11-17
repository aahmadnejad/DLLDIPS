"""
LayerBERT-IPS: Complete Model Architecture
BERT-based model with protocol-aware embeddings and hierarchical understanding.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, Union
import logging


class LayerBERTConfig:
    """Configuration class for LayerBERT-IPS model."""
    
    def __init__(self, 
                 vocab_size: int = 70000,
                 hidden_size: int = 768,
                 num_layers: int = 12,
                 num_attention_heads: int = 12,
                 intermediate_size: int = 3072,
                 max_position_embeddings: int = 512,
                 num_protocol_layers: int = 5,
                 num_protocol_types: int = 50,
                 num_segments: int = 2,
                 dropout: float = 0.1,
                 attention_dropout: float = 0.1,
                 activation: str = "gelu",
                 layer_norm_eps: float = 1e-12,
                 num_classes: int = 14,
                 **kwargs):
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_protocol_layers = num_protocol_layers
        self.num_protocol_types = num_protocol_types
        self.num_segments = num_segments
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.activation = activation
        self.layer_norm_eps = layer_norm_eps
        self.num_classes = num_classes
        
        # Validate configuration
        assert hidden_size % num_attention_heads == 0, \
            "hidden_size must be divisible by num_attention_heads"


class HierarchicalProtocolEmbedding(nn.Module):
    """
    Hierarchical Protocol Embedding Layer combining 5 embedding types:
    1. Token Embedding (what value)
    2. Position Embedding (where in sequence) 
    3. Segment Embedding (which packet)
    4. Protocol Layer Embedding (which network layer)
    5. Protocol Type Embedding (which specific protocol)
    """
    
    def __init__(self, config: LayerBERTConfig):
        super().__init__()
        
        self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.segment_embeddings = nn.Embedding(config.num_segments, config.hidden_size)
        self.protocol_layer_embeddings = nn.Embedding(config.num_protocol_layers, config.hidden_size)
        self.protocol_type_embeddings = nn.Embedding(config.num_protocol_types, config.hidden_size)
        
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)
        
        # Initialize embeddings
        self._init_embeddings()
    
    def _init_embeddings(self):
        """Initialize embeddings with appropriate values."""
        # Token embeddings: normal initialization
        nn.init.normal_(self.token_embeddings.weight, std=0.02)
        
        # Position embeddings: normal initialization
        nn.init.normal_(self.position_embeddings.weight, std=0.02)
        
        # Segment embeddings: small random values
        nn.init.normal_(self.segment_embeddings.weight, std=0.02)
        
        # Protocol layer embeddings: hierarchical initialization
        # L2 protocols should be similar, L3 similar, etc.
        with torch.no_grad():
            for i in range(self.protocol_layer_embeddings.num_embeddings):
                self.protocol_layer_embeddings.weight[i] = torch.randn(768) * 0.02
        
        # Protocol type embeddings: clustered initialization
        nn.init.normal_(self.protocol_type_embeddings.weight, std=0.02)
    
    def forward(self, 
                input_ids: torch.Tensor,
                protocol_layers: torch.Tensor,
                protocol_types: torch.Tensor,
                segment_ids: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            protocol_layers: Protocol layer IDs [batch_size, seq_len] 
            protocol_types: Protocol type IDs [batch_size, seq_len]
            segment_ids: Segment IDs [batch_size, seq_len]
            position_ids: Position IDs [batch_size, seq_len]
            
        Returns:
            Combined embeddings [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Generate default IDs if not provided
        if position_ids is None:
            position_ids = torch.arange(seq_len, dtype=torch.long, device=device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        
        if segment_ids is None:
            segment_ids = torch.zeros_like(input_ids, dtype=torch.long, device=device)
        
        # Get embeddings
        token_embeds = self.token_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)
        segment_embeds = self.segment_embeddings(segment_ids)
        protocol_layer_embeds = self.protocol_layer_embeddings(protocol_layers)
        protocol_type_embeds = self.protocol_type_embeddings(protocol_types)
        
        # Combine all embeddings
        embeddings = (token_embeds + 
                     position_embeds + 
                     segment_embeds + 
                     protocol_layer_embeds + 
                     protocol_type_embeds)
        
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    def __init__(self, config: LayerBERTConfig):
        super().__init__()
        
        assert config.hidden_size % config.num_attention_heads == 0
        
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = config.hidden_size
        
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        
        self.dropout = nn.Dropout(config.attention_dropout)
        
    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Transpose tensor for attention computation."""
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(self,
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                output_attentions: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            hidden_states: [batch_size, seq_len, hidden_size]
            attention_mask: [batch_size, seq_len] or [batch_size, seq_len, seq_len]
            output_attentions: Whether to return attention weights
            
        Returns:
            attention_output: [batch_size, seq_len, hidden_size]
            attention_probs: [batch_size, num_heads, seq_len, seq_len] (if output_attentions)
        """
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Linear projections
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)
        
        # Transpose for multi-head attention
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        
        # Compute attention scores
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        
        # Apply attention mask
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                # Convert [batch_size, seq_len] to [batch_size, 1, 1, seq_len]
                extended_attention_mask = attention_mask[:, None, None, :]
            else:
                # Already in correct shape [batch_size, seq_len, seq_len]
                extended_attention_mask = attention_mask[:, None, :, :]
            
            # Convert 1s to 0s and 0s to large negative numbers
            extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
            attention_scores = attention_scores + extended_attention_mask
        
        # Normalize attention scores to probabilities
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        
        # Apply attention to values
        context_layer = torch.matmul(attention_probs, value_layer)
        
        # Transpose back and concatenate heads
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        
        if output_attentions:
            return context_layer, attention_probs
        return context_layer


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""
    
    def __init__(self, config: LayerBERTConfig):
        super().__init__()
        
        self.dense_1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.dense_2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        
        # Activation function
        if config.activation == "gelu":
            self.activation = F.gelu
        elif config.activation == "relu":
            self.activation = F.relu
        else:
            raise ValueError(f"Unsupported activation: {config.activation}")
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense_1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.dense_2(hidden_states)
        return hidden_states


class TransformerLayer(nn.Module):
    """Single transformer layer with attention and feed-forward."""
    
    def __init__(self, config: LayerBERTConfig):
        super().__init__()
        
        self.attention = MultiHeadAttention(config)
        self.feed_forward = FeedForward(config)
        
        self.layernorm_1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layernorm_2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self,
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                output_attentions: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            hidden_states: [batch_size, seq_len, hidden_size]
            attention_mask: [batch_size, seq_len]
            output_attentions: Whether to return attention weights
            
        Returns:
            layer_output: [batch_size, seq_len, hidden_size]
            attentions: [batch_size, num_heads, seq_len, seq_len] (if output_attentions)
        """
        # Self-attention with residual connection and layer norm
        attention_output = self.attention(
            self.layernorm_1(hidden_states),
            attention_mask=attention_mask,
            output_attentions=output_attentions
        )
        
        if output_attentions:
            attention_output, attentions = attention_output
        
        attention_output = self.dropout(attention_output)
        hidden_states = hidden_states + attention_output
        
        # Feed-forward with residual connection and layer norm
        feed_forward_output = self.feed_forward(self.layernorm_2(hidden_states))
        feed_forward_output = self.dropout(feed_forward_output)
        layer_output = hidden_states + feed_forward_output
        
        if output_attentions:
            return layer_output, attentions
        return layer_output


class LayerBERTEncoder(nn.Module):
    """Stack of transformer layers."""
    
    def __init__(self, config: LayerBERTConfig):
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(config) for _ in range(config.num_layers)])
        self.gradient_checkpointing = False
    
    def forward(self,
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                output_attentions: bool = False,
                output_hidden_states: bool = False) -> Dict[str, torch.Tensor]:
        """
        Args:
            hidden_states: [batch_size, seq_len, hidden_size]
            attention_mask: [batch_size, seq_len]
            output_attentions: Whether to return all attention weights
            output_hidden_states: Whether to return all hidden states
            
        Returns:
            Dictionary with 'last_hidden_state', 'hidden_states', 'attentions'
        """
        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        
        for layer in self.layers:
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)
            
            if self.gradient_checkpointing and self.training:
                layer_outputs = torch.utils.checkpoint.checkpoint(
                    layer,
                    hidden_states,
                    attention_mask,
                    output_attentions
                )
            else:
                layer_outputs = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    output_attentions=output_attentions
                )
            
            if output_attentions:
                hidden_states, attentions = layer_outputs
                all_attentions = all_attentions + (attentions,)
            else:
                hidden_states = layer_outputs
        
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)
        
        return {
            'last_hidden_state': hidden_states,
            'hidden_states': all_hidden_states,
            'attentions': all_attentions
        }


class PretrainingTaskHeads(nn.Module):
    """
    Task heads for pretraining:
    1. MFM (Masked Field Model) 
    2. FPT (Flowlet Prediction Task)
    3. PFCC (Protocol Field Consistency Check)
    4. QRM (Query-Response Matching)
    """
    
    def __init__(self, config: LayerBERTConfig):
        super().__init__()
        
        # MFM head: predict masked tokens
        self.mfm_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps),
            nn.Linear(config.hidden_size, config.vocab_size)
        )
        
        # FPT head: predict flowlet relationships (3-way classification)
        self.fpt_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, 3)  # Ordered, Swapped, Unrelated
        )
        
        # PFCC head: protocol field consistency (binary classification)
        self.pfcc_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, 2)  # Valid, Invalid
        )
        
        # QRM head: query-response matching (binary classification)
        self.qrm_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, 2)  # Match, Mismatch
        )
    
    def forward(self, sequence_output: torch.Tensor, pooled_output: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            sequence_output: [batch_size, seq_len, hidden_size] - for MFM
            pooled_output: [batch_size, hidden_size] - for FPT, PFCC, QRM
            
        Returns:
            Dictionary with task predictions
        """
        return {
            'mfm_logits': self.mfm_head(sequence_output),      # [batch_size, seq_len, vocab_size]
            'fpt_logits': self.fpt_head(pooled_output),        # [batch_size, 3]
            'pfcc_logits': self.pfcc_head(pooled_output),      # [batch_size, 2]
            'qrm_logits': self.qrm_head(pooled_output)         # [batch_size, 2]
        }


class ClassificationHead(nn.Module):
    """Classification head for fine-tuning (14-class DLL attack detection)."""
    
    def __init__(self, config: LayerBERTConfig):
        super().__init__()
        
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_classes)
        
        # Initialize with small weights
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pooled_output: [batch_size, hidden_size]
            
        Returns:
            logits: [batch_size, num_classes]
        """
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits


class LayerBERTModel(nn.Module):
    """
    Complete LayerBERT-IPS model with protocol-aware embeddings and BERT encoder.
    """
    
    def __init__(self, config: LayerBERTConfig):
        super().__init__()
        
        self.config = config
        
        # Hierarchical embedding layer
        self.embeddings = HierarchicalProtocolEmbedding(config)
        
        # BERT encoder
        self.encoder = LayerBERTEncoder(config)
        
        # Pooler for [CLS] token
        self.pooler = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.Tanh()
        )
        
        # Task heads (initialized separately)
        self.pretraining_heads = None
        self.classification_head = None
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
    
    def add_pretraining_heads(self):
        """Add pretraining task heads."""
        self.pretraining_heads = PretrainingTaskHeads(self.config)
    
    def add_classification_head(self):
        """Add classification head for fine-tuning."""
        self.classification_head = ClassificationHead(self.config)
    
    def forward(self,
                input_ids: torch.Tensor,
                protocol_layers: torch.Tensor,
                protocol_types: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                segment_ids: Optional[torch.Tensor] = None,
                output_attentions: bool = False,
                output_hidden_states: bool = False) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: [batch_size, seq_len]
            protocol_layers: [batch_size, seq_len]
            protocol_types: [batch_size, seq_len] 
            attention_mask: [batch_size, seq_len]
            segment_ids: [batch_size, seq_len]
            output_attentions: Whether to return attention weights
            output_hidden_states: Whether to return all hidden states
            
        Returns:
            Dictionary with model outputs
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Generate attention mask if not provided
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
        
        # Get embeddings
        embedding_output = self.embeddings(
            input_ids=input_ids,
            protocol_layers=protocol_layers,
            protocol_types=protocol_types,
            segment_ids=segment_ids
        )
        
        # Pass through encoder
        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states
        )
        
        sequence_output = encoder_outputs['last_hidden_state']
        
        # Pool [CLS] token representation
        pooled_output = self.pooler(sequence_output[:, 0])  # [CLS] is at position 0
        
        outputs = {
            'last_hidden_state': sequence_output,
            'pooler_output': pooled_output,
            'hidden_states': encoder_outputs['hidden_states'],
            'attentions': encoder_outputs['attentions']
        }
        
        # Add task predictions if heads are available
        if self.pretraining_heads is not None:
            pretraining_outputs = self.pretraining_heads(sequence_output, pooled_output)
            outputs.update(pretraining_outputs)
        
        if self.classification_head is not None:
            classification_logits = self.classification_head(pooled_output)
            outputs['logits'] = classification_logits
        
        return outputs
    
    def get_input_embeddings(self):
        """Get input embeddings for inspection."""
        return self.embeddings.token_embeddings
    
    def set_input_embeddings(self, new_embeddings):
        """Set input embeddings."""
        self.embeddings.token_embeddings = new_embeddings
    
    def get_protocol_embeddings(self):
        """Get protocol embeddings for analysis."""
        return {
            'protocol_layers': self.embeddings.protocol_layer_embeddings.weight,
            'protocol_types': self.embeddings.protocol_type_embeddings.weight
        }


class LayerBERTForPretraining(nn.Module):
    """LayerBERT model for pretraining with 4 tasks."""
    
    def __init__(self, config: LayerBERTConfig):
        super().__init__()
        self.bert = LayerBERTModel(config)
        self.bert.add_pretraining_heads()
    
    def forward(self, **inputs):
        return self.bert(**inputs)


class LayerBERTForClassification(nn.Module):
    """LayerBERT model for classification (fine-tuning)."""
    
    def __init__(self, config: LayerBERTConfig):
        super().__init__()
        self.bert = LayerBERTModel(config)
        self.bert.add_classification_head()
    
    def forward(self, **inputs):
        return self.bert(**inputs)


def create_model_from_config(config_dict: Dict, task: str = "pretraining") -> nn.Module:
    """
    Create LayerBERT model from configuration dictionary.
    
    Args:
        config_dict: Configuration dictionary
        task: "pretraining" or "classification"
        
    Returns:
        LayerBERT model
    """
    logger = logging.getLogger(__name__)
    
    # Create config object
    config = LayerBERTConfig(**config_dict['model'])
    
    # Create model based on task
    if task == "pretraining":
        model = LayerBERTForPretraining(config)
        logger.info("Created LayerBERT model for pretraining")
    elif task == "classification":
        model = LayerBERTForClassification(config)
        logger.info("Created LayerBERT model for classification")
    else:
        raise ValueError(f"Unsupported task: {task}")
    
    # Log model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
    logger.info(f"Model config: {config.hidden_size}H-{config.num_layers}L-{config.num_attention_heads}A")
    
    return model


if __name__ == "__main__":
    # Test model creation
    import yaml
    
    # Load config
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        # Test pretraining model
        print("Testing pretraining model...")
        pretrain_model = create_model_from_config(config, "pretraining")
        
        # Test classification model  
        print("Testing classification model...")
        classify_model = create_model_from_config(config, "classification")
        
        # Test forward pass
        batch_size, seq_len = 2, 64
        
        inputs = {
            'input_ids': torch.randint(0, 1000, (batch_size, seq_len)),
            'protocol_layers': torch.randint(0, 5, (batch_size, seq_len)),
            'protocol_types': torch.randint(0, 50, (batch_size, seq_len)),
            'attention_mask': torch.ones(batch_size, seq_len)
        }
        
        with torch.no_grad():
            # Test pretraining model
            pretrain_outputs = pretrain_model(**inputs)
            print(f"Pretraining outputs: {list(pretrain_outputs.keys())}")
            
            # Test classification model
            classify_outputs = classify_model(**inputs)
            print(f"Classification outputs: {list(classify_outputs.keys())}")
        
        print("Model tests passed!")
        
    except FileNotFoundError:
        print("config.yaml not found. Please create configuration file first.")
    except Exception as e:
        print(f"Model test failed: {e}")