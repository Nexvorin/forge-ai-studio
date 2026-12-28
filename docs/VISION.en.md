# Computer vision in Forge AI Studio 0.3.0

[Русский](VISION.md) · [Automatic image captions](CAPTIONS.en.md) · [Teaching photo credits](../examples/pets/LICENSE.md)

Open the computer vision card on the home screen. A project has four stages. Prepare the data, configure the network, train it, then test the saved model on photos, video or camera frames.

## First offline experiment

1. Open lesson 4, the cats and dogs classifier. Prepare the built-in example. The app includes 24 cat photos and 24 dog photos. Each [source record](../examples/pets/sources.json) lists the Wikimedia Commons page, author, CC0 status and SHA-256 digests.
2. Check both classes and all three splits. Seed 42 produces 34 training photos, 10 validation photos and 4 test photos. Changing the seed changes the split.
3. Go to settings. For a short run, choose training from scratch on CPU and the quick experiment preset. For a longer curve choose the balanced preset. Compare an original image with its augmented version, then start training.
4. Compare the training loss with the validation metrics. After the first epoch, the monitor shows a real validation photo and its predicted probabilities. Click the photo to enlarge it.
5. Open the test screen and evaluate the test split. With just four test photos, each mistake shifts accuracy by 25 percentage points. A high score on this set gives limited evidence about performance on other photos.

In lesson 5, prepare the example, outline the shape in the first frame, select its class and save. The other frames have ready-made outlines for comparison. To try object detection or segmentation independently, choose a teaching example and the corresponding task. Forge creates 48 labeled images of ellipses and rectangles locally. Their simple colors and backgrounds make these examples easier than typical photos.

## Your own data

Select a folder or individual files, drag them onto the import area, or enter an absolute local path. Supported formats include JPEG, PNG, BMP, WebP and static GIF. Each file is limited to 32 MiB, 24 million pixels and 16,384 pixels along each side. Select up to 5,000 separate paths and 50,000 images per dataset. Forge applies EXIF orientation and saves local RGB PNG copies. Originals remain untouched. Reduce the resolution if the PNG copy exceeds 32 MiB.

| Task | Prepare | Output |
| --- | --- | --- |
| Classification | Name folders by class, for example `Pets/Cat` and `Pets/Dog`. When importing one root folder, the first subfolder determines the class. For individual files Forge uses the containing folder. | One label per photo across 2–128 classes. Softmax probabilities sum to 100% before rounding. |
| Object detection | Supply an annotation file or begin with unlabeled images. Forge converts shapes and masks to enclosing rectangles. | A class, box and confidence score for each detected object. |
| Segmentation | Draw polygons or masks. Boxes fill the entire rectangle. At overlaps the last shape takes precedence. | Each pixel belongs to one class or the background. The list shows the area covered by each foreground class. |

Check the import warnings. Exact duplicate detection compares dimensions and decoded RGB pixels, ignoring differences in containers and metadata. If labels conflict, Forge keeps the first one. Each folder that contributes at least one valid, unique image becomes a class. If any classes are missing, check the list of unreadable files and look for duplicates across folders.

Very similar thumbnails with equal brightness-gradient patterns enter a common split group. This heuristic can miss related images. Check that frames from one video, multiple views of a single subject and other dependent examples stay in the same split. Look for empty classes and imbalances greater than two to one.

By default, the validation share is 20% and the test share is 10%. Forge rounds by groups, stratifying classification examples by class. A small dataset can end up with no test photos. Training requires reviewed examples in both training and validation. Every classification class needs a training example. Both training and validation must contain at least one annotated object for detection and segmentation. For a true negative, review the frame and save it without objects.

## Annotation editor

![Editing polygon vertices in the annotation workspace, shown in Russian](screenshots/vision/editor.png)

Click a thumbnail or open the editor. Choose a class before drawing. Use the selection tool to change an object's class, drag a vector shape or move its white handles. The brush and eraser edit the selected class's raster mask. Renaming a class affects the entire dataset. Only an unused final class can be removed.

| Keys | Action |
| --- | --- |
| B, P, M, E, V | Box, polygon, brush, eraser, selection |
| Enter, Esc | Close a polygon with three or more points, or cancel the current outline |
| 1–9, Delete | Select a class or remove a selected object |
| Mouse wheel, +, −, 0 | Zoom or reset the view |
| Space and drag, middle mouse button, or the hand tool | Pan |
| Ctrl+Z, Ctrl+Y, Ctrl+Shift+Z | Undo or redo |
| Ctrl+S, ←, → | Save, previous frame, next frame |

The editor keeps up to 50 states for the current frame. When you leave a modified frame, Forge asks whether to save. Each save produces an annotation revision. Queued and running jobs retain their selected revision. If another editor has changed the dataset, reopen it before saving again.

## Annotation interchange

Choose an export format in the dataset version panel. Use **Forge Vision** to migrate a project between installations. It preserves images, class names, all shapes, unreviewed frames, groups and split assignments. Import the folder containing `dataset.json` and `images`. Other exports require every frame to be reviewed. The `splits.json` file documents the original assignments. Reimporting an external annotation format generates new splits.

- **COCO JSON** uses `images`, `categories`, `annotations` and pixel-based `bbox` values. Segmentation supports polygons and uncompressed column-major RLE. Multiple polygons become separate shapes. Dimensions should match the oriented images. Use unique filenames. External links are never opened.
- **YOLO TXT** requires `classes.txt` with one class name per line and a TXT file matching each photo's stem. Each row uses `class cx cy width height` or `class x1 y1 x2 y2 x3 y3 …`. Class IDs start at zero and coordinates range from 0 to 1. For raster masks, choose COCO or PNG.
- **PNG masks** require `classes.txt` and single-channel or indexed PNG files matching the corresponding images' dimensions. Zero is background and one is the first class. Instances of the same class merge into a single region. A missing matching TXT or PNG leaves a frame unreviewed.

Limits include 128 classes, 256 objects per frame and 4,096 vertices per polygon. Each raster layer supports up to 4,194,304 pixels and 100,000 contiguous runs. COCO JSON is limited to 32 MiB and a Forge annotation revision to 48 MiB. Simplify detailed annotations or split larger datasets.

## Training and transfer

![Training settings and an example augmentation](screenshots/vision/settings-en.png)

**Forge CNN** is a compact three-scale convolutional network. **ResNet-18** uses four stages of residual blocks. Both can train from scratch. Classification pools features, detection predicts boxes on a grid with three anchor scales, and segmentation recovers a dense map using features at multiple levels. The network input is a resized RGB square. Consider distortion when your images have a high aspect ratio.

Pro mode exposes the architecture, input resolution from 32 to 512 pixels, AdamW or SGD with momentum, constant or cosine decay, weight decay, CPU threads and checkpoint interval. ResNet-18 requires at least 64 pixels per side. To reduce memory usage, lower resolution and batch size. Increase gradient accumulation to retain a similar effective batch size. Activation checkpointing trades time for memory. Memory and disk estimates are available before launch. Actual usage depends on the device and data. CPU uses FP32. Compatible CUDA devices can use BF16 or FP16.

Training can include random horizontal flips and changes in brightness, contrast and saturation. Boxes and masks flip with their images. Validation and test splits receive no augmentations. Disable flips when they change a label's meaning, for example with directional arrows.

There are two ways to start [transfer learning](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).

1. On a saved model, choose transfer learning and select another dataset. You can freeze the original layers. If the task and ordered classes are identical, all weights transfer. If the task or classes change, only the encoder transfers.
2. Select a local ResNet-18 file or open the ResNet-18 ImageNet card. Forge supports [timm/resnet18.a1_in1k](https://huggingface.co/timm/resnet18.a1_in1k), marked Apache-2.0 on the model card. Weights are not bundled. Review [the conditions for pretrained weights and training data](https://docs.pytorch.org/vision/stable/models.html) before use or redistribution. Downloading from Hugging Face requires explicit confirmation.

The expected [model.safetensors](https://huggingface.co/timm/resnet18.a1_in1k/blob/491b427b45c94c7fb0e78b5474cc919aff584bbf/model.safetensors) file is 46,807,446 bytes with SHA-256 `80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612`. Forge verifies the digest, removes the original ImageNet classifier and creates the output layers required by your task. The source of those weights is recorded in `model.json`.

## Reading results

![Progress and a validation example during transfer from ResNet-18, shown in Russian](screenshots/vision/training.png)

- **Loss** reports the training error and **val_loss** reports the error on separate validation images. Falling training loss alongside increasing validation loss may indicate overfitting.
- **Accuracy** is the fraction of correct image labels or correctly classified pixels, including background. Rows in the confusion matrix are true labels and columns are predictions. Matches appear on the diagonal.
- **Precision** measures the fraction of correct positive predictions. **Recall** measures the fraction of positives found. **F1** is their harmonic mean. Forge averages these metrics across active foreground classes, including classes seen only in predictions.
- **IoU** is intersection area divided by union area. Detection reports mean overlap of correct matches. Segmentation **mIoU** averages class overlaps excluding background.
- Detection **mAP@0.50** counts a match starting at 0.50 overlap. **mAP@0.50–0.95** averages 10 overlap thresholds spaced 0.05 apart. Forge uses 101 recall levels per class with ground truth and up to 100 predictions per frame after duplicate suppression. The confidence slider affects displayed boxes and the confusion matrix. AP uses its own confidence sweep. Forge does not implement COCO's separate size ranges or special crowd rules.

Forge selects the best model on validation accuracy, mAP@0.50 or mIoU. Lower validation loss breaks ties. The test split is held out from model selection. Recovery checkpoints include weights, optimizer state and progress within the epoch. Two rotating slots are used. Select resume after pausing or stopping. If a slot is damaged, Forge checks the previous slot.

## Testing and saving a model

Choose up to 64 photos or drop them into the test area. For video, select a file such as WebM and start local evaluation. The camera requires both a button click and confirmation in the app's native dialog. Audio stays off. A temporary CPU process checks individual frames without saving them to job history or disk. Leaving the page ends the stream. Reopen the source after a long pause. Supported video formats depend on Electron's decoders.

Model export produces `model.safetensors` and `model.json`. Keep both files together. In a new project choose **Open model** and select that folder. Exported models support inference and transfer learning. Resuming a specific training run requires its original library and checkpoints.

## Verification

[Python tests](../tests/test_vision.py) cover CPU training, multiclass inputs, labeling, interchange, damaged files, metrics, stop and recovery. The [Electron test](../tests/ui/vision.mjs) exercises lessons 4 and 5, replay, language switching, training, chart, test split, export, a generated WebM and a synthetic canvas stream. The test does not activate a physical camera.

The [three-color exercise](../tests/ui/vision-coverage.mjs) drops a folder of 34 files onto the import area. Forge skips a broken JPEG, an animated GIF and an exact duplicate under a different label. A near-duplicate stays in the same split as the original. The 31 accepted images form three classes with 18, 8 and 5 examples. With 20% for validation, 20% for testing and seed 42, the training, validation and test splits contain 19, 6 and 6 images.

After three CPU epochs with a 32 × 32 input and batch size 4, Forge CNN classified all six test images correctly. The diagonal shows three turquoise examples, two coral and one lilac. This is a simple synthetic task. A single lilac test image cannot establish reliable performance on that class.

![Confusion matrix and probabilities on synthetic color samples, shown in Russian](screenshots/vision/matrix.png)

A controlled ResNet-18 transfer run on the 48 photos used a 160-pixel input, three epochs, a frozen encoder, seed 42 and learning rate 0.003. The selected model scored 9/10 on validation and 4/4 on the test split. Every frozen encoder tensor matched after transfer to the shapes detector, export and reimport. These numbers describe one small dataset. Evaluate your own project on independent images from its target domain.
