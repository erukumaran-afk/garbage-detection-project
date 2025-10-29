


library(keras3)




dataset_path <- "C:/Users/eruku/OneDrive/Desktop/Dataset/trashnet-master/data/dataset-resized/dataset-resized"

train_ds <- image_dataset_from_directory(
  dataset_path,
  validation_split = 0.2,
  subset = "training",
  seed = 123,
  image_size = c(224, 224),
  batch_size = 32
)

valid_ds <- image_dataset_from_directory(
  dataset_path,
  validation_split = 0.2,
  subset = "validation",
  seed = 123,
  image_size = c(224, 224),
  batch_size = 32
)


num_classes <- 6  

model <- keras_model_sequential() %>%
  layer_rescaling(1/255, input_shape = c(224, 224, 3)) %>%
  layer_conv_2d(filters = 32, kernel_size = 3, activation = "relu") %>%
  layer_max_pooling_2d(pool_size = 2) %>%
  layer_conv_2d(filters = 64, kernel_size = 3, activation = "relu") %>%
  layer_max_pooling_2d(pool_size = 2) %>%
  layer_flatten() %>%
  layer_dense(units = 128, activation = "relu") %>%
  layer_dense(units = num_classes, activation = "softmax")


model %>% compile(
  optimizer = "adam",
  loss = "sparse_categorical_crossentropy",
  metrics = c("accuracy")
)


history <- model %>% fit(
  train_ds,
  validation_data = valid_ds,
  epochs = 5
)

model %>% evaluate(valid_ds)


save_model(model, "trash_cnn_model_6classes.keras")


loaded_model <- load_model("trash_cnn_model_6classes.keras")


predictions <- loaded_model %>% predict(valid_ds)

predicted_classes <- apply(predictions, 1, which.max) - 1 
class_names <- c("cardboard", "glass", "metal", "paper", "plastic", "trash")


predicted_labels <- class_names[predicted_classes + 1]  # +1 because R is 1-based


head(predicted_labels, 10)

