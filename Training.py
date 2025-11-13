# Load the dataset
train_set = YoloTxtDataset(
    images_dir=os.path.join(DATA_PATH, SPLIT_TRAIN, "images"),
    labels_dir=os.path.join(DATA_PATH, SPLIT_TRAIN, "labels"),
    image_size=IMAGE_SIZE,
    S=S,
    B=B,
    C=C,
    names=NAMES,
    normalize=True,
    augment=True
)
test_set = YoloTxtDataset(
    images_dir=os.path.join(DATA_PATH, SPLIT_TEST, "images"),
    labels_dir=os.path.join(DATA_PATH, SPLIT_TEST, "labels"),
    image_size=IMAGE_SIZE,
    S=S,
    B=B,
    C=C,
    names=NAMES,
    normalize=True,
    augment=False   # di solito disattivato per test
)

train_loader = DataLoader(
    train_set,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    persistent_workers=True,
    drop_last=True,
    shuffle=True
)
test_loader = DataLoader(
    test_set,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    persistent_workers=True,
    drop_last=True
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# set_detect_anomaly(True) allows for detecting anomaly values in the autograd
# engine. In case of anomaly, such as NaN values, it raises an error showing the
# call stack, to easier debug which operation might have created the invalid
# values. Without setting this global flag, the invalid values would just be
# created and the training might be broken (e.g. if it updates any parameter
# to NaN).
torch.autograd.set_detect_anomaly(True)  # Check for NaN value in loss
writer = SummaryWriter() # for using TensorBoard functionalities
now = datetime.now()     # for timing the execution

model = YOLOv1ResNet().to(device)
# Alternatively, we could use another backbone network: eg. the YOLOv1 defined above.
# model = YOLOv1().to(device)
loss_function = SumSquaredErrorLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)
# Adam works better. To use SGD with momentum and weight decay:
# optimizer = torch.optim.SGD(
#     model.parameters(),
#     lr=config.LEARNING_RATE,
#     momentum=0.9,
#     weight_decay=5E-4
# )

# Learning rate scheduler (NOT STRICTLY NEEDED)
# scheduler = torch.optim.lr_scheduler.LambdaLR(
#     optimizer,
#     lr_lambda=scheduler_lambda
# )

# Create folders
root = os.path.join(
    'models',
    'yolo_v1',
    now.strftime('%m_%d_%Y'),
    now.strftime('%H_%M_%S')
)
weight_dir = os.path.join(root, 'weights')
if not os.path.isdir(weight_dir):
    os.makedirs(weight_dir)

# Metrics
train_losses = np.empty((2, 0))
test_losses = np.empty((2, 0))
train_errors = np.empty((2, 0))
test_errors = np.empty((2, 0))


def save_metrics():
    np.save(os.path.join(root, 'train_losses'), train_losses)
    np.save(os.path.join(root, 'test_losses'), test_losses)
    np.save(os.path.join(root, 'train_errors'), train_errors)
    np.save(os.path.join(root, 'test_errors'), test_errors)

#####################
#       Train       #
#####################
for epoch in tqdm(range(WARMUP_EPOCHS + EPOCHS), desc='Epoch'):
    model.train()
    train_loss = 0
    for data, labels, _ in tqdm(train_loader, desc='Train', leave=False):
        data = data.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        predictions = model.forward(data)
        loss = loss_function(predictions, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() / len(train_loader)
        del data, labels

    # Step and graph scheduler once an epoch
    # writer.add_scalar('Learning Rate', scheduler.get_last_lr()[0], epoch)
    # scheduler.step()

    train_losses = np.append(train_losses, [[epoch], [train_loss]], axis=1)
    writer.add_scalar('Loss/train', train_loss, epoch)

    if epoch % 4 == 0:
        model.eval()
        with torch.no_grad():
            test_loss = 0
            for data, labels, _ in tqdm(test_loader, desc='Test', leave=False):
                data = data.to(device)
                labels = labels.to(device)

                predictions = model.forward(data)
                loss = loss_function(predictions, labels)

                test_loss += loss.item() / len(test_loader)
                del data, labels
        test_losses = np.append(test_losses, [[epoch], [test_loss]], axis=1)
        writer.add_scalar('Loss/test', test_loss, epoch)
        save_metrics()
save_metrics()
torch.save(model.state_dict(), os.path.join(weight_dir, 'final'))