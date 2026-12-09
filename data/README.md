# Data

The training data is not included in this repository. It is a YOLO-format licence-plate dataset of about 25,000 images, mixing street photos with CCTV and toll-booth footage, split into train, val and test.

Expected layout after unzipping into `data/dataset/`:
```
images/{train,val,test}/*.jpg
labels/{train,val,test}/*.txt   # one line per plate: class x_center y_center width height (normalised)
```
The notebook's audit section removes 1,197 unlabelled images and 288 orphan labels from train. It then writes `dataset_licenseplate_clean.zip`.
