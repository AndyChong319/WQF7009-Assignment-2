# Trained Model Checkpoint

The trained VGG16 model checkpoint is not included in this repository because of its large file size.

Download the checkpoint from:

https://drive.google.com/drive/folders/134e3NP8lHaCCIdgPks9dKdwEiKWFx3qs?usp=drive_link

Required filename:
```
brain_tumor_vgg16.pth
```
After downloading, place the file in this directory.

The evaluation script uses this checkpoint to perform model evaluation, LRP and Grad-CAM visualisation without retraining the model.
