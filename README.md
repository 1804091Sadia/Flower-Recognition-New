# Flower Recognition with Transfer Learning

A five-class image classifier (daisy, dandelion, roses, sunflowers, tulips) built with TensorFlow/Keras. A MobileNetV2 network pre-trained on ImageNet reaches **89.1% validation accuracy** after 10 epochs.

## Dataset

The TensorFlow [flower_photos](https://www.tensorflow.org/datasets/catalog/tf_flowers) dataset: **3,670 photos** in 5 classes. It is split 80/20 with seed 123, giving 2,936 training and 734 validation images. Images are resized to 224 × 224.

## Method

- **Input pipeline:** `tf.keras.utils.image_dataset_from_directory` with `cache()`, `shuffle()` and `prefetch()` for faster training.
- **Data augmentation:** random horizontal flip, rotation (±10%) and zoom (±10%).
- **Model:** frozen MobileNetV2 base → global average pooling → dense layer (128, ReLU) → dropout (0.4) → softmax over the 5 classes.
- **Training:** Adam optimiser (learning rate 1e-4), sparse categorical cross-entropy, 10 epochs, batch size 32.

## Results

| Epoch | 1 | 4 | 7 | 10 |
|---|---:|---:|---:|---:|
| Validation accuracy | 76.6% | 86.4% | 88.1% | **89.1%** |
| Validation loss | 0.783 | 0.429 | 0.361 | 0.335 |

Training accuracy at epoch 10 was 87.4%, close to the validation accuracy, so the model is not overfitting. The notebook also plots the training and validation accuracy and loss curves.

## Next steps

- Train the small custom CNN that is defined in the notebook (three convolution blocks) as a from-scratch baseline. It is not trained in this version.
- Fine-tune the top layers of MobileNetV2 with a lower learning rate.
- Add a confusion matrix to see which flowers are confused with each other.

## How to run

1. Download and extract the [flower_photos dataset](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz).
2. Open `Flower_Recognition_F.ipynb` in Google Colab (a GPU runtime is recommended) and set `data_dir` to the extracted folder.
3. Run all cells.

## License

The code is released under the [MIT License](LICENSE). The flower_photos dataset is not included and keeps its own licence.

## Author

**Sadia Islam Nova** · [Portfolio](https://1804091sadia.github.io) · [LinkedIn](https://www.linkedin.com/in/sadia-islam-nova)
