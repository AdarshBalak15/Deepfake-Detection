# Training Process Configuration

# Optimization parameters
BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
OPTIMIZER = 'adamw'  # 'adam', 'sgd', 'adamw'

# Learning rate scheduler
LR_SCHEDULER = 'cosine'  # 'step', 'plateau', 'cosine', 'none'
LR_STEP_SIZE = 5
LR_GAMMA = 0.1

# Loss parameters
LOSS_TYPE = 'weighted_bce'  # 'bce', 'focal', 'weighted_bce'
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0
REAL_LOSS_WEIGHT = 1.0
DEEPFAKE_LOSS_WEIGHT = 1.5

# Validation & Evaluation
VAL_SPLIT = 0.2
SEED = 42
SAVE_BEST_ONLY = True
EARLY_STOPPING_PATIENCE = 3
