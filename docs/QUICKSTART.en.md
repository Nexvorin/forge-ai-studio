# Your first project

[Русский](QUICKSTART.md) · [Guide](../README.md)

[Install Forge](INSTALL.en.md) and open `Forge AI Studio.exe`. The sample projects run offline on CPU. No personal photos, account or password are required. If you have an older 0.2.0 library, start with the [copy and migration guide](MIGRATION.en.md).

![Example projects on Home](screenshots/v030/home-en.png)

## Get a first answer

1. From Home choose **Basic → Language models** and open **Parcel routing**. Check which fields determine a parcel's route.
2. Select **Train on CPU**. Studio prepares 192 short dialogues, builds a tokenizer and trains a small Transformer. Wait for all stages to finish. Use **Ctrl+J** to open the queue.
3. Choose **Test in chat** and send the proposed question unchanged. Compare the reply with the **Test reference**. Change one order field and see whether the predicted route changes. A new place name can lead to an incorrect answer.
4. Return to **Home** and open the project again. **Projects** lets you compare two training curves. **Models** shows saved versions. To bring your own material, use the [seven-step guide](LANGUAGE.en.md).

## Classify photos

Start lesson 4 and prepare the example. Expect 24 cat photos and 24 dog photos. Seed 42 gives 34 training, 10 validation and 4 test images. Go to settings, choose CPU and the quick experiment preset, then start training. Compare the predicted probability with the example on the right. Evaluate the test split at the end. Each mistake on these four photos changes the score by 25 percentage points. See [training and annotation](VISION.en.md).

## Generate an image

Open lesson 6 and select **Use practice set**. Keep **Forge Pixel** and start a short training run. When it finishes, generate an image using the exact caption from the gallery. Keep the seed, change one word and compare the results.

For your own model, open **Image generation → From scratch** and choose **U-Net** or **DiT**. Pair `lake.png` with UTF-8 text in `lake.txt`. Include several distinct examples of each concept. Select **No text · images only** for unconditional training. To attach an encoder later, open a saved unconditional version, choose **Add text conditioning**, select paired data and start with **Bridge only**. Check memory requirements and trainable parameters before starting. See [all three training scenarios and limitations](IMAGING.en.md).

## Take a break

Save a checkpoint, pause and wait for confirmation. After reopening, resume from the project. If you run out of memory, reduce the batch size or resolution for a new run. To retain trained weights, start from a compatible checkpoint. Consult [resource planning](HARDWARE.en.md) before scaling up.

Press **F1** for help, **Ctrl+K** for command search, **Ctrl+B** to collapse the sidebar. Switch to **Pro** for detailed controls. See [troubleshooting](TROUBLESHOOTING.en.md) for advice by symptom.
