from datasets.coolblue_instance import CoolblueInstance

# Initialize data module
data = CoolblueInstance(
    path="datasets/sr",
    batch_size=4,
    img_size=(640, 640),
    num_classes=80
)

# Setup the datasets
data.setup()

# Check sizes
print(f"Train images: {len(data.train_dataset)}")
print(f"Val images: {len(data.val_dataset)}")

# Also check batch counts
train_loader = data.train_dataloader()
val_loader = data.val_dataloader()

print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")