library(keras3)

# ✅ Correct function name
loaded_model <- load_model("trash_cnn_model_6classes.keras")

# Class names
class_names <- c("cardboard", "glass", "metal", "paper", "plastic", "trash")

# Image path (update if needed)
image_path <- "C:/Users/eruku/OneDrive/Desktop/Paper.jpg"

# Preprocess image
img <- image_load(image_path, target_size = c(224, 224))
img_array <- image_to_array(img)
img_batch <- array_reshape(img_array, c(1, dim(img_array)))
img_batch <- img_batch / 255  # normalize same as training

# Predict
predictions <- predict(loaded_model, img_batch)

# Result
predicted_index <- which.max(predictions)
predicted_class <- class_names[predicted_index]
confidence <- max(predictions)

cat(sprintf("Predicted Class: %s\nConfidence: %.2f%%\n", predicted_class, confidence * 100))

