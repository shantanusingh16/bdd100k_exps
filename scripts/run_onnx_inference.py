import onnxruntime as ort
import cv2
import numpy as np
from typing import List, Tuple


def load_onnx_and_compute_embeddings(
    model_path: str,
    image_filepaths: List[str],
    input_size: Tuple[int, int] = (224, 224),
    batch_size: int = 1,  # Changed default to 1
    ) -> np.ndarray:
    """
    Load ONNX model and compute embeddings for given image filepaths using CUDA.
    
    Args:
        model_path: Path to the ONNX model file
        image_filepaths: List of image file paths
        input_size: Target input size (width, height) for the model
        batch_size: Number of images to process at once (model dependent)
        normalize: Whether to normalize images with ImageNet stats
        mean: Mean values for normalization (RGB)
        std: Standard deviation values for normalization (RGB)
    
    Returns:
        numpy array of embeddings with shape (num_images, embedding_dim)
    """
    
    # Create ONNX Runtime session with CUDA provider
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(model_path, providers=providers)
    
    # Get input name and shape from the model
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    
    print(f"Model input name: {input_name}")
    print(f"Model input shape: {input_shape}")
    print(f"Using provider: {session.get_providers()[0]}")
    
    # Check if model has fixed batch size
    if input_shape[0] != -1 and batch_size != input_shape[0]:
        print(f"Warning: Model expects batch size {input_shape[0]}, adjusting from {batch_size}")
        batch_size = input_shape[0]
  

    def preprocess_image(image_path, input_size=(224, 224), mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375)):
        """
        Preprocess the input image-path.

        Args:
            image_path (str): Path to the input image.
            input_size (tuple): Target input size. Defaults to (224, 224).
            mean (tuple): Mean values for normalization. Defaults to (123.675, 116.28, 103.53).
            std (tuple): Standard deviation values for normalization. Defaults to (58.395, 57.12, 57.375).

        Returns:
            numpy.ndarray: Preprocessed input data.
        """
        # Load image
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Fixed: was using undefined 'img' variable
        input_data = cv2.resize(image, input_size)
        input_data = (input_data - np.array(mean)) / np.array(std)
        input_data = input_data.astype(np.float32)
        input_data = np.transpose(input_data, (2, 0, 1))
        input_data = np.expand_dims(input_data, axis=0)
        return input_data
    

    def process_batch(batch_paths: List[str]) -> np.ndarray:
        """Process a batch of images."""
        batch_images = []
        for path in batch_paths:
            try:
                img = preprocess_image(path)  # Pass input_size parameter
                batch_images.append(img)
            except Exception as e:
                print(f"Error processing {path}: {e}")
                # Add zero tensor for failed images
                batch_images.append(np.zeros((1, 3, input_size[1], input_size[0]), dtype=np.float32))
        
        # Handle case where we have fewer images than batch size
        while len(batch_images) < batch_size:
            # Pad with zeros if needed
            batch_images.append(np.zeros((1, 3, input_size[1], input_size[0]), dtype=np.float32))
        
        # Stack into batch tensor and ensure float32
        batch_tensor = np.concatenate(batch_images, axis=0).astype(np.float32)
        
        # Run inference
        outputs = session.run(None, {input_name: batch_tensor})
        
        # Return only the embeddings for actual images (not padding)
        actual_batch_size = len(batch_paths)
        return outputs[0][:actual_batch_size]
    
    # Process images in batches
    all_embeddings = []
    num_batches = (len(image_filepaths) + batch_size - 1) // batch_size
    
    print(f"Processing {len(image_filepaths)} images in {num_batches} batches of size {batch_size}...")
    
    for i in tqdm(range(0, len(image_filepaths), batch_size), desc="Computing embeddings"):
        batch_paths = image_filepaths[i:i + batch_size]
        batch_embeddings = process_batch(batch_paths)
        all_embeddings.append(batch_embeddings)
    
    # Concatenate all embeddings
    embeddings = np.concatenate(all_embeddings, axis=0)
    
    print(f"Computed embeddings shape: {embeddings.shape}")
    
    return embeddings


if __name__ == "__main__":
    embeddings = load_onnx_and_compute_embeddings(
        model_path='../models/dinov2_vitb14.onnx',
        image_filepaths=image_fps,
        input_size=(224, 224),
        batch_size=1
    )
    print(embeddings.shape)  # Should print (2, embedding_dim)
    np.save('../outputs/bdd100k_embeddings.npy', embeddings)